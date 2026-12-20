# -*- coding: utf-8 -*-
"""节点：prepare / audit / plan / health（从 agentic_gan.py 拆出，行为不变）。"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import pathlib
import re
import sys
import time
from agentic_pkg.config import (
    AGENT_VERSION, VM_TARGET, VM_SSH_KEY, VM_MCP_URL,
    cfg, _quiet_mode, _load_env_file, _ENV_ORIGIN, BUDGET, _EXPLORE_MAX)
from agentic_pkg.mcp import McpClient
from agentic_pkg.curves import (
    parse_error, _pulse_wave_pwl, load_curves, build_curve_digest,
    _interp, rms_errors_by_page, _page_of_curve, _domain_of_page, _is_iv_current)
from agentic_pkg.core import *  # noqa: F401,F403
from agentic_pkg.core import _ROOT_DIR, _ask_stream  # 私有名不被 * 导入，显式取
from agentic_pkg.knowledge import (
    kb_params, param_catalog_for_llm, _load_combo_doc, load_combos,
    _coupling_hint_text, _families_from_facts, reference_order, _domain_of_stage, DOMAIN_PARAMS, _domain_of_params)
from agentic_pkg.state import AgenticState, AgenticContext
from agentic_pkg.prompts import (
    DECIDE_METRIC_HINT, PLAN_PROMPT, PICK_PROMPT, DECIDE_PROMPT, PLAN_SUBMIT_TOOL,
    _LANG as _PROMPT_LANG)
from agentic_pkg.feature_templates import (templates_doc as _templates_doc,
                                           profiles_table as _profiles_table)

from langchain_anthropic import ChatAnthropic
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

sys.stdout.reconfigure(encoding="utf-8")


async def _prepare_hspice_node(ctx, state: AgenticState, _p) -> dict:
    """本地 HSPICE 后端的 prepare。

    MeQLab 路径要建工程/模型源/数据源；本地后端没有这些对象，等价准备是：
      模型卡加载（参数全集）→ 尺寸温度（数据 device 字段）→ 数据源表 →
      固定参数 / 显式开关 / 恢复参数写回。
    画像与数据曲线仍由 audit 节点的公共逻辑建立（纯本地解析，不依赖后端）。
    """
    mcp = ctx.get("mcp")
    data_path = str(ctx.get("data_path") or "")
    if not data_path or not pathlib.Path(data_path).exists():
        raise RuntimeError(f"数据文件不存在：{data_path}")
    # 数据源名：与 MeQLab 路径同一派生规则
    source = ctx.get("source") or cfg("prepare", "data_source", default="")
    if not source:
        stem = pathlib.Path(data_path).stem
        source = re.sub(r"[^0-9a-zA-Z]+", "_", stem).strip("_").lower() or "data"
    ctx["source"] = source

    card = ctx.get("model_card") or cfg("prepare", "model_card", default="")
    if not card:
        raise RuntimeError("HSPICE 后端需要模型卡：--model-card 或 prepare.model_card")
    if not pathlib.Path(card).exists():
        raise RuntimeError(f"模型卡不存在：{card}")
    mcp.load_card(card)

    geo = _device_geometry_from_data(data_path)
    hard_missing = [k for k in ("w", "l") if k not in geo]
    if hard_missing:
        raise RuntimeError(f"数据缺少尺寸字段：{hard_missing}，无法在正确尺寸下提参")
    mcp.set_geometry(geo)
    _p(f"         尺寸温度：总宽={geo['w']:g}m l={geo['l']:g}m "
       f"t={geo['t'] if 't' in geo else '沿用卡 tnom'}")

    def _pms_domain(pth: str) -> str:
        try:
            txt = pathlib.Path(pth).read_text(errors="ignore")
        except Exception:
            return "iv"
        for g in re.findall(r"\{group=([^,}]+)", txt):
            d = _domain_of_page(g)
            if d != "iv":
                return d
        return "iv"

    ctx["sources"] = {source: {"filter": f"{source}(Sweep)",
                               "data_path": data_path}}
    ctx["extra_paths"] = {}
    ctx["extra_excludes"] = {}
    ctx["source_domains"] = {source: _pms_domain(data_path)}
    ctx["sp_pages"] = {}
    ctx["pulse_sources"] = {}
    if ctx["source_domains"][source] != "iv":
        _p(f"         ⚠️ 数据域={ctx['source_domains'][source]}："
           "本地 HSPICE 后端目前只支持 IV 域（CV/S/Pulse 页会被跳过）")

    # 固定参数 / 显式开关（与 MeQLab 路径同一配置来源）
    _fx = {}
    try:
        _cf = cfg("prepare", "fixed_params", default=None)
        if isinstance(_cf, dict):
            _fx.update(_cf)
        _ef = (os.environ.get("AGENTIC_GAN_FIXED_PARAMS") or "").strip()
        if _ef:
            _fx.update(json.loads(_ef))
    except Exception as e:
        _p(f"         ⚠️ 固定参数配置解析失败：{type(e).__name__}: {e}")
    _fx = {str(k): float(v) for k, v in _fx.items()
           if isinstance(v, (int, float))}
    if _fx:
        ctx["fixed_params"] = _fx
        for k, v in _fx.items():
            await mcp.setp(ctx, k, v)
        _p(f"         固定模型参数（不参与搜索）={_fx}")

    _swf = {}
    try:
        _cf_sw = cfg("prepare", "switches", default=None)
        if isinstance(_cf_sw, dict):
            _swf.update(_cf_sw)
        _ef_sw = (os.environ.get("AGENTIC_GAN_SWITCHES") or "").strip()
        if _ef_sw:
            _swf.update(json.loads(_ef_sw))
    except Exception as e:
        _p(f"         ⚠️ 显式开关配置解析失败：{type(e).__name__}: {e}")
    _valid = set(switch_params())
    _swf = {str(k): int(v) for k, v in _swf.items()
            if k in _valid and isinstance(v, (int, float))}
    if _swf:
        ctx["forced_switches"] = _swf
        for k, v in _swf.items():
            await mcp.setp(ctx, k, v)
        _p(f"         显式物理开关（覆盖 plan/decide）={_swf}")

    # 恢复运行：把断点参数写回本地参数表
    if state.get("resumed") and (state.get("params") or {}):
        n = 0
        for k, v in state["params"].items():
            if v is None:
                continue
            r = await mcp.setp(ctx, k, float(v))
            if "错误" not in str(r):
                n += 1
        _p(f"         写回恢复参数 {n}/{len(state['params'])}")
    return {}


async def prepare_node(state: AgenticState, runtime: Runtime) -> dict:
    """Phase -1：确认工程 / 模型源 / 数据源就绪。失败显式抛错，不静默继续。"""
    ctx = runtime.context
    mcp: McpClient = ctx["mcp"]
    _resume_mode = bool(state.get("resumed"))
    _quiet = _resume_mode or os.environ.get("AGENTIC_GAN_QUIET") == "1"

    def _p(*a, **k):
        if not _quiet:
            print(*a, **k)

    # 本地 HSPICE 后端：没有 MeQLab 工程/模型源/数据源，改走本地初始化
    # （只准备模型卡、尺寸、数据源表与固定参数；画像/曲线由 audit 建立）。
    if ctx.get("backend") in ("hspice", "hspice-mcp"):
        _p("[prepare] Phase -1 · 本地 HSPICE 后端")
        return await _prepare_hspice_node(ctx, state, _p)

    # 恢复时 prepare 的 MCP 调用（数据重新上传/加载）是重复信息，一并静默
    try:
        mcp.suppress_log = _quiet
    except Exception:
        pass
    _p("[prepare] Phase -1 · 环境准备")
    _sync_vm_tools()
    project = ctx["project"]
    model = ctx["model"]
    # 解析后的数据源名必须写回 ctx —— 其他节点读的是 ctx["source"]，
    # 只放在局部变量里会导致「prepare 用对的名字、下游退回默认名」。
    # 数据源名：优先 Context → config → **从数据文件名派生**。
    # 之前默认写死 "cree_np"，导致 CV / Pulse / S 参数数据也挂着 cree_np 的名字，
    # 日志和工程里完全看不出这份数据到底是什么。
    source = ctx.get("source") or cfg("prepare", "data_source", default="")
    if not source:
        stem = pathlib.Path(ctx.get("data_path") or "").stem
        source = re.sub(r"[^0-9a-zA-Z]+", "_", stem).strip("_").lower() or "data"
    ctx["source"] = source

    # ① 工程
    # ⛔ open_project 对不存在的工程会**静默失败**（返回不含"错误"），
    #    agent 会继续在上一个遗留工程上操作：工程/模型源/数据源/视图全是旧工程的，
    #    导致仿真电流差多个量级、scan 全部 Δ=0（实测过）。
    #    默认每次运行 generate 一个带时间戳的新工程，从根上消除残留；
    #    确需复用旧工程时显式开 prepare.reuse_project=true（并接受残留风险）。
    # 恢复模式下静默 prepare 的重复输出（见函数开头的 _p）

    _reuse = bool(cfg("prepare", "reuse_project", default=False)
                  or _resume_mode
                  or os.environ.get("AGENTIC_GAN_REUSE_PROJECT") == "1")
    if not _reuse:
        project = f"{project}_{time.strftime('%m%d-%H%M%S')}"
        ctx["project"] = project
        # 参数名兼容（r37）：不同 pmms 版本的 generate_project 不同——
        # 新版用 project_path（与 gRPC GenerateProjectRequest 一致），
        # 部分旧版用 project_name。传错会返回 "unexpected keyword argument"
        # 而不是建工程；open_project 又会静默成功，导致在旧工程上跑。
        r = await _generate_project(mcp, project)
        if "错误" in (r or ""):
            raise RuntimeError(f"generate_project 失败：{r[:200]}")
        _p(f"         新建工程：{project}（每次运行隔离）"
           f"{' — ' + (r or '').splitlines()[0][:50] if r else ''}")
    else:
        # r78：优先用 VM 目录判断存在性；MCP exist_project 的参数名是
        # project_path（不是 project_name），传错会误判 → 重复 generate。
        _exists = _vm_project_exists(project)
        if _exists is None:
            ex = await mcp.call("exist_project", {"project_path": project})
            _exists = "是" in (ex or "")
        if not _exists:
            r = await _generate_project(mcp, project)
            if "错误" in (r or ""):
                raise RuntimeError(f"generate_project 失败：{r[:200]}")
            _p(f"         新建工程：{(r or '').splitlines()[0][:60]}")
        else:
            _p(f"         复用工程：{project}")
    r = await mcp.call("open_project", {"project_path": project})
    if r and "错误" in r:
        raise RuntimeError(f"open_project 失败：{r[:160]}")
    _p(f"         工程已打开：{project}")

    # ② 模型源
    ms = await mcp.call("list_model_sources")
    # r31：每次运行强制重建模型源。2008 是长期运行的实例，上一工程（如 S2S3）
    # 的模型源内存状态会被新工程继承（实测 S2S4 的 eta0/vdscale 变成上一轮中间值），
    # 只“存在就复用”会让断点写回被残留状态覆盖。
    _existing = re.findall(r"名称：\s*(\S+?)[，,]", ms or "")
    if _existing:
        for _m in sorted(set(_existing)):
            await mcp.call("remove_model_source", {"model_source_name": _m})
        _p(f"         旧模型源已移除：{sorted(set(_existing))}（每次运行重建）")
    if True:  # r31：无条件重建（原条件 model not in ms）
        card = ctx.get("model_card") or cfg("prepare", "model_card", default="")
        if not card:
            raise RuntimeError("缺少 model_card，无法加载模型")
        # 尺寸温度导入：从数据 device 字段读 w/l/t，动态生成 SUBCKT 尺寸正确的
        # 模型卡。w/l 是 SUBCKT 实例参数，set_param/add_devicecopy 都设不到（实测），
        # 只能改模型卡文件（历史 IV 的 cree_006d_final_v4.lib 就是这么做的）。
        geo = _device_geometry_from_data(ctx.get("data_path") or "")
        # r19：w/l 是硬性条件（尺寸错 → 电荷/电流全错）；温度字段允许缺失——
        # Primarius SP 输出的 S 参数 pms 只有 lr/wr、没有 t。此时沿用模型卡
        # 的 tnom（_apply_device_to_card 不改 tnom），并显式告知口径。
        hard_missing = [k for k in ("w", "l") if k not in geo]
        if hard_missing:
            _p(f"         ⛔ 数据 device 字段缺尺寸：{hard_missing}，"
                  f"提参需在正确尺寸下进行 → 中止")
            raise RuntimeError(f"数据缺少尺寸字段：{hard_missing}")
        if "t" not in geo:
            _p("         ⚠️ 数据 device 无温度字段（如过 S 参数 pms）"
                  " → 沿用模型卡 tnom，不改 tnom")
        # 复用工程时，若工程里已有上次生成的 geo 卡，直接复用
        # （尺寸/温度/ nf 已正确），不再从模板卡读取改写——模板卡 ssh 偶发瞬断
        # 曾让 prepare 直接崩溃（2026-11-07）。
        _geo_card = f"/tmp/MeqlabProjects/{project}/user/model_card_geo.lib"
        _reuse_card = bool(state.get("resumed")
                           or os.environ.get("AGENTIC_GAN_REUSE_PROJECT") == "1")
        if _reuse_card and _vm_file_exists(_geo_card):
            card = _geo_card
            _p(f"         复用工程模型卡 {card}（跳过模板卡改写）")
        else:
            card = _apply_device_to_card(card, geo, project)
        _nf = geo.get("nf", 1)
        _t_txt = (f"t={geo['t']:g}℃" if "t" in geo else "t=沿用卡 tnom")
        _p(f"         尺寸温度导入：device 总宽={geo['w'] * _nf:g}m"
              f"（{_nf:g} 指 × {geo['w']:g}m）；模型卡 nf=1"
              f" l={geo['l']:g}m {_t_txt} → {card}")
        r = await mcp.call("load_model", {
            "path": card,
            "format": cfg("prepare", "model_format", default="hspice")})
        if r and "错误" in r:
            raise RuntimeError(f"load_model 失败：{r[:160]}")

        # model_suite_id：取刚加载的那个（ID 最大），不硬编码 0
        ms_id = 0
        la = await mcp.call("list_available_models")
        ids = [int(x) for x in re.findall(r"ID:\s*(\d+)", la or "")]
        if ids:
            ms_id = max(ids)

        # ⚠️ model_name 要的是 lib 里的 .subckt / .model 名，而 ctx["model"]
        # 是「模型源名」（MeQLab 自动生成的 <subckt>_N）。实测传错或不传都会
        # 返回 "addModelSources returned empty"，且不报参数错误 —— 模型源静默
        # 缺失，后续 get_param 全部 "model source not found"。
        sub = _model_name_from_card(card)
        if not sub:
            raise RuntimeError(f"无法从模型卡解析 .SUBCKT/.MODEL 名：{card}")
        r = await mcp.call("add_model_source", {
            "model_suite_id": ms_id, "model_name": sub, "simulator": "Nano"})
        if (r and "错误" in r) or "共 0 个" in (r or ""):
            raise RuntimeError(f"add_model_source 失败：{(r or '(空返回)')[:200]}")
        _p(f"         模型源已添加：{r.splitlines()[0][:70]}")
        m_actual = re.search(r"名称：\s*(\S+?)[，,]", r or "")
        if m_actual and m_actual.group(1) != model:
            _p(f"         ⚠️ 实际模型源名 {m_actual.group(1)} ≠ 预期 {model}"
                  f" → 后续改用实际名")
            ctx["model"] = m_actual.group(1)

        # r53：固定模型参数（数据给定的工艺/几何量，如 tbar/epsilon/lsg/ldg）。
        # 来源：prepare.fixed_params（dict）或 AGENTIC_GAN_FIXED_PARAMS（JSON）。
        # 这些参数在模型源加载后统一 set_param，并写入 ctx 供 plan/fit 排除。
        _fx = {}
        try:
            _cf = cfg("prepare", "fixed_params", default=None)
            if isinstance(_cf, dict):
                _fx.update(_cf)
            _ef = (os.environ.get("AGENTIC_GAN_FIXED_PARAMS") or "").strip()
            if _ef:
                _fx.update(json.loads(_ef))
        except Exception as _e:
            _p(f"         ⚠️ 固定参数配置解析失败：{type(_e).__name__}: {_e}")
        _fx = {str(k): float(v) for k, v in _fx.items()
               if isinstance(v, (int, float))}
        if _fx:
            ctx["fixed_params"] = _fx
            _p(f"         固定模型参数（不参与搜索）={_fx}")
            _fx_bad = []
            for _k, _v in _fx.items():
                try:
                    await mcp.setp(ctx, _k, _v)
                    _got = await mcp.getp(ctx, _k)
                    if (isinstance(_got, (int, float))
                            and abs(float(_got) - _v) > max(1e-12, abs(_v) * 1e-6)):
                        _fx_bad.append(f"{_k}: 目标 {_v:g} / 实际 {_got:g}")
                except Exception as _e:
                    _fx_bad.append(f"{_k}({type(_e).__name__})")
            _p(f"         [fixed] 回读："
                  + ("全部生效" if not _fx_bad else "；".join(_fx_bad)))

        # r54：显式物理开关（可选）。来源：prepare.switches 或
        # AGENTIC_GAN_SWITCHES（JSON）。只接受知识库 is_switch 清单内的键；
        # 显式值覆盖 plan/LLM 与 decide 的 switch_change（不允许被改回去）。
        _sw_f = {}
        try:
            _cf_sw = cfg("prepare", "switches", default=None)
            if isinstance(_cf_sw, dict):
                _sw_f.update(_cf_sw)
            _ef_sw = (os.environ.get("AGENTIC_GAN_SWITCHES") or "").strip()
            if _ef_sw:
                _sw_f.update(json.loads(_ef_sw))
        except Exception as _e:
            _p(f"         ⚠️ 显式开关配置解析失败：{type(_e).__name__}: {_e}")
        _valid_sw = set(switch_params())
        _sw_f = {str(k): int(v) for k, v in _sw_f.items()
                 if k in _valid_sw and isinstance(v, (int, float))}
        if _sw_f:
            ctx["forced_switches"] = _sw_f
            _p(f"         显式物理开关（覆盖 plan/decide）={_sw_f}")
            for _k, _v in _sw_f.items():
                try:
                    await mcp.setp(ctx, _k, _v)
                except Exception as _e:
                    _p(f"         ⚠️ 设置显式开关 {_k} 失败："
                          f"{type(_e).__name__}: {_e}")

        # r33：记录决定阶段选参的模型开关。典型用途：S 阶段在 rgatemod=0 时
        # rshg/xgw 根本不进方程（asmhemt.va:1089 `if (rgatemod!=0)`），J 必然全零；
        # 而 rdsmod=1 时 rsc/rdc 串在 intrinsic 两端，对 S 参数有效。
        # 这些值必须在 plan 之前拿到（plan 节点没有 MCP），否则只能靠 LLM 猜。
        _sw = {}
        # r67：循环变量不能叫 _p（会覆盖本函数的静默打印 helper _p）。
        for _swp in ("rgatemod", "rdsmod", "gatemod", "trapmod", "shmod", "fp1mod"):
            try:
                _v = await mcp.getp(ctx, _swp)
                if _v is not None:
                    _sw[_swp] = int(_v)
            except Exception:
                pass
        if _sw:
            ctx["model_switches"] = _sw
            _p(f"         模型开关（阶段选参依据）={_sw}")

    # ③ 数据源 —— 每次都必须按本次数据重建：
    #    filter 的扫描范围由数据决定，沿用旧 filter 会让模型只仿真到上一次的
    #    栅压/漏压范围，数据里多出来的点就永远取不到（实测：模型只覆盖了
    #    31% 的数据范围，5 条特征全程求值为 None）。
    ds = await mcp.call("list_data_sources")
    if source in (ds or ""):
        rm = await mcp.call("remove_data_source", {"data_source_name": source})
        if rm and "错误" in rm:
            raise RuntimeError(f"remove_data_source 失败：{rm[:160]}")
        _p(f"         旧数据源已移除：{source}（按本次数据重建）")
    remote = await _ensure_data_on_vm(mcp, ctx, project)
    r = await mcp.call("load_data", {
        "data_type": 0, "path": remote, "data_source_name": source,
        "device_type": cfg("prepare", "device_type", default="MOSFET"),
        "device_polarity": cfg("prepare", "device_polarity", default="NMOS")})
    if r and "错误" in r:
        raise RuntimeError(f"load_data 失败：{r[:200]}")
    # S 参数源（r17/r22）：extract_spec 仍调用（生成 Spec 页，供 QA/器件参数检查），
    # 但**测量 filter 用 Ordinary Page 的 sp(Sweep)**。
    # 依据：官方 11-05 回复“优化调参不要用 Multiple Page 叠图 filter，用 Ordinary Page”；
    # 2010 实测：sp(Sweep) 空页 4 视图、聚合 0.1849；sp(Spec_Freq)（Multiple）0.5389。
    _is_sp = False
    try:
        _txtp = pathlib.Path(ctx.get("data_path") or "").read_text(errors="ignore")
        _is_sp = ("{group=spar" in _txtp.lower() or "s11r" in _txtp.lower())
    except Exception:
        pass
    if _is_sp:
        _sp_r = await mcp.call("extract_spec", {"data_source_name": source})
        _p(f"         S 参数源：extract_spec → {(_sp_r or '')[:60]}")
    r = await mcp.call("build_filter_by_data", {"data_source_name": source})
    if r and "错误" in r:
        raise RuntimeError(f"build_filter_by_data 失败：{r[:200]}")
    _p(f"         数据源已加载并重建 filter：{source}"
          + ("（S 源：Ordinary Sweep）" if _is_sp else ""))

    # ── 额外数据源（多特性联调）──────────────────────────────
    # config: prepare.extra_sources = [{"name": "cv_only", "path": "...pms"}]。
    # ⚠️ 不能把 IV 与 CV 拼成一个 pms：load_data 会报「数据加载成功」但不注册
    # 数据源（list_data_sources 为空 → build_filter 报 source not found）。
    # 2026-11-03 对照实验：单 CV ✅ / 单 IV ✅ / 合并 ❌，与格式无关。
    ctx["sources"] = {source: {"filter": f"{source}(Sweep)",
                               "data_path": ctx.get("data_path")}}
    ctx["extra_paths"] = {}
    ctx["extra_excludes"] = {}
    _extra_cfg = cfg("prepare", "extra_sources", default=[]) or []
    _env_x = (os.environ.get("AGENTIC_GAN_EXTRA_SOURCES") or "").strip()
    if _env_x:
        try:
            # r188：resume_run.py 传的是 "@<json 文件>"（--extras @file），
            # 旧实现只 json.loads → 额外源被静默忽略，S/CV/IG/Pulse 源全部缺失
            # （实测 S 域 J 回退主源 f1，列范数恒 0）。
            if _env_x.startswith("@"):
                _env_x = pathlib.Path(_env_x[1:]).read_text(encoding="utf-8")
            _extra_cfg = json.loads(_env_x)
            _p(f"         额外数据源（环境变量）{len(_extra_cfg)} 个")
        except Exception as e:
            _p(f"         ⚠️ AGENTIC_GAN_EXTRA_SOURCES 解析失败（忽略）：{e}")
    for ex in _extra_cfg:
        name = str((ex or {}).get("name") or "").strip()
        path = str((ex or {}).get("path") or "").strip()
        if not name or not path:
            continue
        if name == source:
            _p(f"         ⚠️ 额外数据源与主源同名（{name}）→ 跳过")
            continue
        if name in (await mcp.call("list_data_sources") or ""):
            await mcp.call("remove_data_source", {"data_source_name": name})
            _p(f"         旧数据源已移除：{name}（额外源，按本次数据重建）")
        _xctx = {**ctx, "data_path": path, "source": name}
        remote_x = await _ensure_data_on_vm(mcp, _xctx, project)
        r = await mcp.call("load_data", {
            "data_type": 0, "path": remote_x, "data_source_name": name,
            "device_type": cfg("prepare", "device_type", default="MOSFET"),
            "device_polarity": cfg("prepare", "device_polarity", default="NMOS")})
        if r and "错误" in r:
            raise RuntimeError(f"额外数据源 {name} load_data 失败：{r[:200]}")
        # load_data 对不认识的格式会「假成功」——必须回查列表确认真的注册了
        if name not in (await mcp.call("list_data_sources") or ""):
            raise RuntimeError(f"额外数据源 {name} 未注册"
                               f"（load_data 返回成功但 list 为空，格式不被接受）")
        # S 参数额外源（r17/r22）：与主源同口径——extract_spec 仍调用，
        # 但测量 filter 用 (Sweep)（Ordinary Page）。
        _is_sp_x = False
        try:
            _txtx = pathlib.Path(path).read_text(errors="ignore")
            _is_sp_x = ("{group=spar" in _txtx.lower() or "s11r" in _txtx.lower())
        except Exception:
            pass
        if _is_sp_x:
            _sp_xr = await mcp.call("extract_spec", {"data_source_name": name})
            _p(f"         额外 S 参数源 extract_spec → {(_sp_xr or '')[:60]}")
        r = await mcp.call("build_filter_by_data", {"data_source_name": name})
        if r and "错误" in r:
            raise RuntimeError(f"额外数据源 {name} build_filter 失败：{r[:200]}")
        ctx["sources"][name] = {"filter": f"{name}(Sweep)", "data_path": path}
        ctx["extra_paths"][name] = path
        _ex = [str(x) for x in ((ex or {}).get("exclude_pages") or []) if str(x)]
        if _ex:
            ctx["extra_excludes"][name] = _ex
            _p(f"         额外源页排除（不参与误差）：{_ex}")
        _p(f"         额外数据源已加载并重建 filter：{name}")

    # 数据源 → 域（2026-11-05）：J 的观测向量必须覆盖该参数所属域的数据源。
    # 之前 export_vec 写死主源（IV），CV 参数在 IV 曲线上不可观测 → J 恒零 →
    # cgdo/cgdl/vdsatcv 被剔除、CV 阶段整段跳过（五套里 cgdl 全部未辨识）。
    # 域由各源 pms 的 group 名判定（cgs_/cgd_ → cv，spar → s，pulse → pulse）。
    def _pms_domain(_p: str) -> str:
        try:
            _txt = pathlib.Path(_p).read_text(errors="ignore")
        except Exception:
            return "iv"
        for _g in re.findall(r"\{group=([^,}]+)", _txt):
            _d = _domain_of_page(_g)
            if _d != "iv":
                return _d
        return "iv"

    ctx["source_domains"] = {
        _s: _pms_domain(str(_v.get("data_path") or ""))
        for _s, _v in (ctx.get("sources") or {}).items()}
    # r28：S 源按偏置页分批（空页一次只有 4 组；正确 page_string 可覆盖全部）
    ctx["sp_pages"] = {}
    for _s, _v in (ctx.get("sources") or {}).items():
        if ctx["source_domains"].get(_s) == "s":
            _specs = _sp_page_specs(str(_v.get("data_path") or ""))
            if _specs:
                ctx["sp_pages"][_s] = _specs
    if ctx["sp_pages"]:
        _p("         S 页覆盖：" + "，".join(
            f"{_s}={len(_v)} 页/{(len(_v)+3)//4} 批"
            for _s, _v in ctx["sp_pages"].items()))
    # r39：Pulse 源 → set_mediate（否则 pulse 页永远 NaN）。
    # 旧 pmms 没有 set_mediate → 打印警告，不阻塞其他域。
    ctx["pulse_sources"] = {}
    for _s, _v in (ctx.get("sources") or {}).items():
        if ctx["source_domains"].get(_s) != "pulse":
            continue
        try:
            _ok_p = await _pulse_setup(mcp, ctx, _s, str(_v.get("data_path") or ""))
            ctx["pulse_sources"][_s] = {"path": _v.get("data_path"), "mediate": _ok_p}
        except Exception as _e:
            _p(f"         ⚠️ pulse mediate 配置失败（{type(_e).__name__}）：{_e}")
    _p(f"         数据源域：{ctx['source_domains']}")

    # 恢复运行（可选）：prepare 重建了工程/模型源，必须把恢复的
    # state.params 重新写回模型，否则 init 会跳过、fit 从默认卡开始。
    if state.get("resumed") and (state.get("params") or {}):
        _n = 0
        _fail = []
        for _k, _v in state["params"].items():
            if _v is None:
                continue
            _want = float(_v)
            try:
                await mcp.setp(ctx, _k, _want)
                _cur = await mcp.getp(ctx, _k)
                _tol = max(1e-12, abs(_want) * 1e-3)
                if _cur is None or abs(float(_cur) - _want) > _tol:
                    await mcp.setp(ctx, _k, _want)      # 重设一次
                    _cur = await mcp.getp(ctx, _k)
                if _cur is not None and abs(float(_cur) - _want) <= _tol:
                    _n += 1
                else:
                    _fail.append((_k, _want, _cur))
            except Exception as _e:
                _fail.append((_k, _want, f"ERR {type(_e).__name__}"))
        if not _quiet_mode():
            _p(f"         写回校验 {_n}/{_n + len(_fail)} 通过")
        if _fail:
            _p("         ⚠️ 写回未生效：" + "；".join(
                f"{k}: 目标 {v:g} → 实际 {c}" for k, v, c in _fail[:8]))

    # ⛔ 已删 prepared 标记（死字段，2026-10-28）：完成态由 status 表达，无人读 prepared
    try:
        mcp.suppress_log = False
    except Exception:
        pass
    return {}


async def audit_node(state: AgenticState, runtime: Runtime) -> dict:
    """Phase 0：只产出「数据里有什么」——画像 + 曲线。

    不计算任何形状指标：特征由 plan 用曲线原语自己定义。
    """
    ctx = runtime.context
    if not _quiet_mode():
        print("[audit ] Phase 0 · 数据画像")
    _quiet = bool(state.get("resumed")) or os.environ.get("AGENTIC_GAN_QUIET") == "1"
    def _p(*a, **k):
        if not _quiet:
            print(*a, **k)
    # 多数据源（如 IV + CV）：页/组清单合并，每页带 source
    profile = _merged_profile(ctx)
    if profile.get("sources") and len(profile["sources"]) > 1:
        _p(f"         多数据源画像：{' + '.join(profile['sources'])}"
              f" → {len(profile.get('pages') or [])} 页")
    if profile.get("error"):
        _p(f"         ⚠️ 数据画像解析失败：{profile['error']}")
    else:
        _p(f"         数据画像：{profile.get('n_groups')} 组 / "
              f"{len(profile.get('pages') or [])} 页 / 向量 {profile.get('vector_length')} 维")
    # 曲线也合并：CV 特征（cgs_step_start…）与 _ensure_cv_stage_order 的
    # Cgd 判定都靠它；只取主源时，IV+CV 联调下 CV 阶段不会自动补出来。
    curves = load_curves(ctx.get("data_path") or "")
    # r57：曲线键→数据组名（页名）映射，页映射的数据驱动来源。
    _cpm = curve_page_map(ctx.get("data_path") or "")
    for _n, _xp in (ctx.get("extra_paths") or {}).items():
        _c = load_curves(_xp)
        _cm = curve_page_map(_xp)
        # 被页级排除的电容（如 cds）曲线也必须排除：否则 plan 的 curve_names
        # 里仍有 Cds@vds，LLM 会定义 Cds 特征进入目标，而误差不含 Cds 页
        # → 目标与误差口径不一致（2026-11-03 自检发现）。
        _ex = (ctx.get("extra_excludes") or {}).get(_n) or []
        if _ex:
            _c = {k: v for k, v in _c.items()
                  if not any(k.lower().startswith(str(x).lower()) for x in _ex)}
            _cm = {k: v for k, v in _cm.items()
                   if not any(k.lower().startswith(str(x).lower()) for x in _ex)}
        _dup = set(curves) & set(_c)
        if _dup:
            _p(f"         ⚠️ 额外源曲线键与主源重名（保留主源）：{sorted(_dup)[:5]}")
        curves.update({k: v for k, v in _c.items() if k not in curves})
        _cpm.update({k: v for k, v in _cm.items() if k not in _cpm})
    ctx["curve_pages"] = _cpm
    if curves:
        _p(f"         数据曲线：{len(curves)} 条可寻址"
              f"（页映射 {len(_cpm)} 条）")
    # 归一化尺度：数据侧各物理量的固定 RMS。J / 投影 / 数据侧向量共用这一份，
    # 保证 cgso/cgdo 这类参数在 J 里可比（不随参数扰动变）。
    ctx["data_scales"] = data_scales(ctx.get("data_path") or "")
    # r150：J/投影按源归一化，尺度必须逐源保存（CV 的 Cgs 与 IV 的 Id 不能共用）
    ctx["data_scales_by_source"] = {
        _s: data_scales(str(_v.get("data_path") or ""))
        for _s, _v in (ctx.get("sources") or {}).items()
        if _v.get("data_path")}
    # 页名预检（一次性）：把数据源里真实存在的页名缓存到 ctx。
    # 之后 view_pages 先过滤 profile 的页名，「0 视图」就只剩「仿真未完成」，
    # 不再和「页名写错」混在一起（dense 慢仿真曾被误判重试 111 次）。
    try:
        _mcp = ctx.get("mcp")
        if _mcp is not None:
            # r60：视图侧数据驱动——逐源空页探测 MeQLab 实际视图组，
            # 不再把数据 pms 的 group 名直接当 page_string。
            _spages = {}
            _doms = ctx.get("source_domains") or {}
            for _s in (ctx.get("sources") or {}):
                if _doms.get(_s) in ("s", "pulse"):
                    continue
                _info = await _mcp.probe_source_pages(ctx, _s)
                _spages[_s] = _info
                _p(f"         视图探测 {_s}：mode={_info.get('mode')} "
                      f"视图组={_info.get('n')}")
            ctx["source_pages"] = _spages
            _cats = await _mcp.probe_page_categories(ctx)
            if _cats:
                ctx["page_categories"] = _cats
                _p(f"         可用页名（{len(_cats)}）：{sorted(_cats)[:8]}")
    except Exception as e:
        _p(f"         ⚠️ 页名探测失败（忽略，后续仍可运行）：{type(e).__name__}")
    # 数据曲线写进 ctx：evaluate_point / check 需要它来算官方口径 RMS
    # （逐页 RMSE/max|y_data|），不能只放在 state 里。
    ctx["data_curves"] = curves
    # 特征模板的参考尺度取数据侧曲线（目标/量程不随模型侧滑移）
    from agentic_pkg.feature_templates import set_reference
    set_reference(curves, ctx.get("curve_pages") or {})
    return {"dataset_profile": profile, "data_curves": curves}


async def _plan_with_truncation_retry(msgs: list, lang: str = "zh") -> dict:
    """plan LLM 调用；输出被 max_tokens 截断时保留 thinking，注入 50k 硬预算提示重试一次。

    r193：不关闭 thinking，只在重试时追加一条「硬预算仅 50k」提示，让模型更早收敛
    并在上限前输出完整 plan JSON 草稿。重试仍失败则抛出，由 plan_node 兜底
    （沿用快照/默认阶段表）。
    """
    _tools = [get_equations, get_parameters, PLAN_SUBMIT_TOOL]

    async def _call(_msgs: list, tag: str) -> dict:
        return await _ask_with_tools(
            _msgs, _tools, thinking=True, tag=tag, max_rounds=2,
            submit_name="submit_plan")

    try:
        return await _call(msgs, "plan")
    except RuntimeError as e:
        _s = str(e)
        if "max_tokens" not in _s and "截断" not in _s:
            raise
        print("         ⚠️ plan 输出截断 → 注入硬预算提示后重试一次（保留 thinking）")
        if str(lang).lower() == "en":
            hint = (
                "[RETRY · previous output was truncated at the 65536-token hard limit] "
                "For this retry, treat the hard budget as **50000 tokens total** "
                "(thinking + text), and reserve **at least 15000 tokens** for the "
                "complete plan JSON draft. Converge the analysis early and prioritize "
                "decisions; stop thinking and output the complete draft before the "
                "limit. Do not omit required fields.")
        else:
            hint = (
                "【重试 · 上次输出在 65536 token 硬上限处被截断】"
                "本次重试把硬预算视为 **50000 token（thinking + 正文合计）**，"
                "并为完整 plan JSON 草稿**至少预留 15000 token**。"
                "请尽早收敛分析、优先给出决策；在达到上限前停止思考并输出完整草稿，"
                "不要省略必填字段。")
        return await _call(list(msgs) + [{"role": "user", "content": hint}],
                           "plan_retry")


async def _repair_plan(plan: dict, errors: list, lang: str = "zh") -> dict:
    """一次修复请求：把特征校验错误回给模型，只修错误项后重新提交。"""
    if str(lang).lower() == "en":
        head = ("The plan JSON below failed feature validation. Fix ONLY the listed "
                "problems (targets out of range, units, template params, expression "
                "types); keep everything else unchanged. Think it through, write the "
                "complete corrected plan JSON as a draft in your reply, and it will "
                "be submitted verbatim in the next round.")
        label = "Errors:"
    else:
        head = ("下面的 plan JSON 在特征校验中失败。请只修复列出的问题"
                "（目标超量程/单位/模板参数/表达式类型），其余保持不变。"
                "先思考，并在正文写出完整修正后的 plan JSON 草稿，"
                "下一轮会要求你原样提交。")
        label = "校验错误："
    msg = (head + "\n\n" + label + "\n"
           + "\n".join("- " + str(e) for e in errors[:12])
           + "\n\nplan JSON:\n" + json.dumps(plan, ensure_ascii=False))
    res = await _ask_with_tools(
        [{"role": "user", "content": msg}], [PLAN_SUBMIT_TOOL],
        thinking=True, tag="plan_repair", max_rounds=1,
        submit_name="submit_plan")
    if isinstance(res, dict) and isinstance(res.get("submitted"), dict):
        args = res["submitted"]
        _j("plan_submit", plan=args, repair=True)
        return args
    return {}


async def plan_node(state: AgenticState, runtime: Runtime) -> dict:
    """Phase 0.5：让 LLM 从曲线特征推导提参计划（顺序 + 护栏）。不预设标准。"""
    ctx = runtime.context
    if not _quiet_mode():
        print("[plan  ] Phase 0.5 · 提参规划（LLM）")
    # 模板的参考尺度（数据侧曲线/profile）：恢复运行也要重新注入，
    # 保证模型侧求值沿用同一目标。
    from agentic_pkg.feature_templates import set_reference
    if state.get("data_curves"):
        set_reference(state["data_curves"], ctx.get("curve_pages") or {})
    # 恢复运行时沿用已保存的 plan，避免重复调用 LLM、日志重复大段思考。
    # 运行中需要调整阶段表时，由 decide 的 revise_stage_order 动作完成
    # （LLM 自主决定，不依赖外部环境变量）。
    # 断点恢复但 state 里没有 plan：沿用上次成功写入的 plan 快照，
    # 避免为了拿特征/阶段表再调一次 LLM。
    if state.get("resumed") and not state.get("plan"):
        _snap_plan = _load_plan_snapshot(ctx)
        if _snap_plan:
            state = {**state, "plan": _snap_plan}
            if not _quiet_mode():
                print("         [resume] state 无 plan → 沿用 plan 快照")
    if state.get("resumed") and state.get("plan"):
        if not _quiet_mode():
            print("         沿用已保存的 plan")
        _p0 = state["plan"]
        # r80：旧 plan 可能没有 S 域入口（生成 plan 时数据侧还没解析 S 曲线）。
        # 恢复时只补 S 入口（纯代码、不重规划），保证 S 域至少有一个可访问的
        # 阶段；其它 ensure 不重跑，避免改变旧计划的语义。
        _before = len((_p0 or {}).get("stage_order") or [])
        _p0 = _ensure_s_stage_order(_p0, ctx)
        _after = len((_p0 or {}).get("stage_order") or [])
        if _after > _before and not _quiet_mode():
            print(f"         [resume] 旧 plan 补 S 入口：{_before} → {_after} 组")
        # 数据事实只做提示：是否把折返参数排进阶段表，由 LLM 在 decide 的
        # revise_stage_order 里自主决定。
        _hint_ig_foldback(_p0, _detect_ig_foldback(
            state.get("data_curves") or {}))
        _p0 = _ensure_ua_feature(_p0, state.get("data_curves") or {})
        _ret = {"plan": _p0,
                "feature_baseline": state.get("feature_baseline") or {}}
        if _p0.pop("_objective_revised", False):
            _ret["best_loss"] = None
            print("         [plan] loss 口径已变化 → best_loss 重置"
                  "（best 判定暂按 err）")
        return _ret

    catalog = {"params": param_catalog_for_llm(ctx)}

    # r56：曲线摘要覆盖主源 + 全部额外源（CV/S/Pulse/IG）——只给主源会让
    # LLM 看不到其它页的实际偏置/形状，容易照搬旧题假设定义特征。
    _pairs = [(ctx.get("source") or "data", ctx.get("data_path") or "")]
    _pairs += list((ctx.get("extra_paths") or {}).items())
    _dig = []
    for _i, (_nm, _pp) in enumerate(_pairs):
        if not _pp:
            continue
        _dg = build_curve_digest(
            _pp,
            max_groups=(6 if _i == 0 else 2),
            max_vgs=(6 if _i == 0 else 4),
            max_pts=(24 if _i == 0 else 12))
        _dig.append(f"### 数据源 {_nm}\n{_dg}")
    digest = "\n\n".join(_dig)
    # 多源时用合并画像：否则 LLM 看不到 CV 页，stage_order 不会给 CV 参数留阶段
    facts = _merged_profile(ctx)
    # 全域宏观认知（2026-11-05）：域存在性/页数/共享参数/建议顺序，随 data_facts 注入
    facts["domain_profile"] = _domain_profile(state, ctx)
    # r69：从数据计算效应证据（IG/Ron/温度/pulse/S），让 plan 不凭经验关掉
    # 数据支持的效应（rdsmod/gatemod/shmod/trapmod）。
    facts["effect_evidence"] = _effect_evidence(
        state.get("data_curves") or {}, facts)
    # 栅流折返（正栅压段 Id 被栅二极管分流）——供 plan/decide 判断
    # 「这段残差不是沟道参数能修的」。
    _fb = _detect_ig_foldback(state.get("data_curves") or {})
    if _fb:
        facts["ig_foldback"] = _fb
        _k0 = next(iter(_fb))
        print(f"         [foldback] Id-Vg 栅流折返：{len(_fb)} 条曲线 "
              f"（Vds={_k0}: 峰值 Vgs={_fb[_k0]['peak_vgs']}，"
              f"末端 Id={_fb[_k0]['end_id']:.3g}A，"
              f"Ig_end={_fb[_k0]['ig_at_end']}A）")
    # r75：显式开关配置是既成事实，plan 必须在此基础上排阶段
    # （否则 LLM 建议 trapmod=0、stage 无 trap 组，health 却强制 trapmod=2）。
    _forced_sw = (ctx or {}).get("forced_switches") or {}
    if _forced_sw:
        facts["fixed_switches"] = dict(_forced_sw)
        print(f"         已锁定开关（plan 必须遵循）：{_forced_sw}")
    # r77：固定模型参数同样是锁定项，plan 必须在其基础上理解曲线（哪些行为
    # 由固定量决定），而不是把它们当作可拟合参数或特征目标。
    _fixed_p = (ctx or {}).get("fixed_params") or {}
    if _fixed_p:
        facts["fixed_params"] = dict(_fixed_p)
        print(f"         已锁定参数（不可拟合）：{_fixed_p}")
    prior = prior_text(facts)
    if facts.get("error"):
        print(f"         ⚠️ 数据事实解析失败：{facts['error']}")
    else:
        dims = facts.get("dimensions") or {}
        summary = {k: (v if len(v) <= 6 else f"{len(v)} 个值") for k, v in dims.items()}
        print(f"         数据事实：{facts['n_groups']} 组，维度 {summary}")

    resp = None
    try:
        # 固定流程：思考/工具轮先想清楚 → 追加一轮强制 submit_plan 提交，
        # 结果格式由 input_schema 约束——不再靠文本解析/事后校验兜底。
        _plan_msgs = PLAN_PROMPT.format_messages(
            curve_digest=digest,
            param_catalog=json.dumps(catalog.get("params", {}), ensure_ascii=False, indent=1),
            data_facts=json.dumps(_compact_facts(facts), ensure_ascii=False, indent=1),
            effect_evidence=json.dumps(
                facts.get("effect_evidence") or {},
                ensure_ascii=False, indent=1),
            prior=prior,
            metric_glossary=JAC_METRIC_GLOSSARY,
            order_hint=reference_order(facts),
            curve_names="、".join(sorted(state.get("data_curves") or {})) or "（暂无）",
            coupling_hint=_coupling_hint_text(),
            templates_doc=_templates_doc(_PROMPT_LANG),
            page_table=_profiles_table(),
        )
        resp = await _plan_with_truncation_retry(_plan_msgs, _PROMPT_LANG)
        plan = resp.get("submitted") if isinstance(resp, dict) else None
        if not isinstance(plan, dict):
            raise RuntimeError("plan 未通过 submit_plan 工具提交")
        print(f"         [plan] submit_plan 已提交："
              f"特征 {len(plan.get('features') or [])} 条，"
              f"param_bounds {len(plan.get('param_bounds') or [])} 条，"
              f"阶段 {len(plan.get('stage_order') or [])} 组")
        # 提交后校验 + 一次修复：特征在数据上不可求值时，把错误清单回给模型
        # 只修这些项（预算 1 次），避免"思考里排除了、交卷时又写回去"。
        if plan.get("features") and state.get("data_curves"):
            _v0, _e0 = eval_features_detailed(plan, state["data_curves"])
            if _e0:
                _err_list = [f"{n}: {msg}" for n, msg in _e0.items()]
                print(f"         ⚠️ plan 特征校验失败 {len(_err_list)} 条 → 请求修复")
                for _e in _err_list[:6]:
                    print(f"            - {_e}")
                try:
                    _fixed = await _repair_plan(plan, _err_list, _PROMPT_LANG)
                    if _fixed.get("features"):
                        _v1, _e1 = eval_features_detailed(_fixed,
                                                          state["data_curves"])
                        if len(_e1) < len(_e0):
                            plan = _fixed
                            print(f"         ✅ 修复后不可求值特征降到 {len(_e1)} 条")
                        else:
                            print("         ⚠️ 修复未改善 → 保留原 plan")
                except Exception as _e:
                    print(f"         ⚠️ 修复请求失败（忽略）："
                          f"{type(_e).__name__}: {str(_e)[:120]}")
    except Exception as e:
        print(f"         ⚠️ 规划失败（{type(e).__name__}: {str(e)[:200]}）"
              f"→ 用默认阶段表")
        plan = {}
        try:
            raw = _text_of(resp.content) if resp is not None else ""
            if raw:
                print(f"         原始输出（前 4000 字）：{raw[:4000]}")
            # 兜底：整份解析失败时，至少把开关结论抢救出来。开关决定量级
            # （r63 实测：rdsmod/gatemod 归零使基线从 ~1 掉到 0.40 且 IG/电阻
            # 参数无效），比阶段表更不该丢。
            _m = re.search(r'"switches"\s*:\s*(\{[^{}]*\})', raw)
            if _m:
                _sw = json.loads(_m.group(1), strict=False)
                plan = {"switches": _sw}
                print(f"         ⚠️ plan 整体解析失败 → 已单独抢救 switches={_sw}")
        except Exception:
            pass
        # 失败兜底：有上次成功快照就用它（特征/阶段表/开关），
        # 否则连特征定义都没有，decide 等于盲跑。
        _snap_plan = _load_plan_snapshot(ctx)
        if _snap_plan:
            _sw_keep = (plan or {}).get("switches")
            plan = dict(_snap_plan)
            if _sw_keep:
                plan["switches"] = _sw_keep
            print("         [plan] 规划失败 → 沿用上次 plan 快照"
                  "（特征/阶段表/开关）")

    # ── 搜索范围与典型值：plan 依据数据特征给出，替代原来写死的 BOUNDS ──
    # 同一份判断拆成两个用途：nominal 当搜索起点，[lo,hi] 定搜索边界。
    set_search_bounds({})
    set_search_nominal({})
    pb_raw, nom_raw = {}, {}
    _pinned = set(((ctx or {}).get("fixed_params") or {}).keys())
    _pinned_dropped = []
    for item in plan.get("param_bounds") or []:
        if isinstance(item, dict) and item.get("param"):
            # r77：固定参数不是自由参数——plan 若仍给出范围/典型值，直接忽略
            if str(item["param"]) in _pinned:
                _pinned_dropped.append(str(item["param"]))
                continue
            pb_raw[item["param"]] = [item.get("lo"), item.get("hi")]
            _n = item.get("nominal")
            if isinstance(_n, (int, float)):
                nom_raw[item["param"]] = float(_n)
    if _pinned_dropped:
        print(f"         忽略固定参数的 param_bounds：{sorted(set(_pinned_dropped))}")
    # r88：ua/ub 常被给 0 或 1e-9 以下（等于关闭跨导压缩）。用知识库
    # extraction.ref_numeric 的典型量级兜底，保证 ua 从可辨识的非零值起步。
    for _p in ("ua", "ub"):
        _typ = (((kb_params().get(_p) or {}).get("extraction") or {})
                .get("ref_numeric"))
        if not isinstance(_typ, (int, float)) or _typ <= 0:
            continue
        _cur = nom_raw.get(_p)
        if _cur is None or abs(float(_cur)) < float(_typ) * 0.5:
            nom_raw[_p] = float(_typ)
            print(f"         [plan] {_p} 初值不可辨识（{_cur}）→ "
                  f"知识库典型量级 {_typ:g}")
    set_search_bounds(pb_raw)
    set_search_nominal(nom_raw)
    if _SEARCH_BOUNDS:
        desc = ", ".join(f"{k}[{v[0]:g}, {v[1]:g}]" for k, v in _SEARCH_BOUNDS.items())
        print(f"         搜索范围（plan 依数据给出）：{desc}")
        if _SEARCH_NOMINAL:
            nd = ", ".join(f"{k}={v:g}" for k, v in _SEARCH_NOMINAL.items())
            print(f"         典型值（作初值候选）：{nd}")
        else:
            print("         ⚠️ plan 未给 nominal → 初值只用模型卡默认 + 数据反推")
    else:
        print("         ⚠️ plan 未给 param_bounds → 搜索范围退回模型定义域")

    # 曲线可达性校验：expr 只能引用数据里真实存在的曲线。
    # 求值失败还会发生在「算子用法错误」上（如把标量 find_at 塞进 log10 的
    # curve 字段），此时原因不是曲线缺失——eval_features_detailed 会区分开，
    # 避免诊断把人引向错误的排查方向（2026-12-19 实测被误导过一次）。
    fv_data, fv_err = (eval_features_detailed(plan, state.get("data_curves"))
                       if plan.get("features") else ({}, {}))
    if plan.get("features"):
        bad = {n for n, v in fv_data.items() if v is None}
        if bad:
            detail = "；".join(f"{n}（{fv_err.get(n) or '未知原因'}）"
                              for n in sorted(bad))
            print(f"         ⚠️ 剔除 {len(bad)} 条无法求值的特征：{detail}")
            plan["features"] = [f for f in plan["features"]
                                if isinstance(f, dict) and f.get("name") not in bad]
            obj = plan.setdefault("objective", {})
            if obj.get("terms"):
                obj["terms"] = [t for t in obj["terms"]
                                if isinstance(t, dict) and t.get("feature") not in bad]
            for key in ("guardrails", "feature_to_param"):
                if plan.get(key):
                    plan[key] = [x for x in plan[key]
                                 if isinstance(x, dict) and x.get("feature") not in bad]
            if not plan["features"]:
                print("         ⛔ 所有特征都被剔除 → 形状项为空，搜索将退化为纯误差")

    # 物理范围校验：plan 自己声明每个特征的 valid_range（不是目标值，而是
    # 「这个量在物理/定义上允许出现的范围」）。数据侧求值越界，通常说明
    # expr 的取点窗口或符号写错（实测 iv_step12：ss_vds10 的窗口取到
    # 1e-4~1e-2 A，算出 51.55 mV/dec，低于玻尔兹曼极限 60）。此时基线不可信，
    # 把该特征从 objective/guardrails 里剔除，避免搜索追一个错误目标。
    bad_range = {}
    for f in (plan.get("features") or []):
        if not isinstance(f, dict):
            continue
        vr = f.get("valid_range")
        if not (isinstance(vr, list) and len(vr) == 2
                and all(isinstance(x, (int, float)) for x in vr)):
            continue
        v = fv_data.get(f.get("name"))
        if not isinstance(v, (int, float)):
            continue
        lo, hi = sorted((float(vr[0]), float(vr[1])))
        if not (lo <= v <= hi):
            bad_range[f["name"]] = (v, lo, hi, str(f.get("why_range") or "")[:80])
    if bad_range:
        for _n, (_v, _lo, _hi, _why) in bad_range.items():
            print(f"         ⚠️ 基线越界：{_n}={_v:.4g} 不在 valid_range "
                  f"[{_lo:g}, {_hi:g}]｜{_why}")
        print(f"         ⚠️ 剔除 {len(bad_range)} 条基线不可信的特征"
              f"（expr 取点窗口/符号可能写错）")
        plan["features"] = [f for f in plan["features"]
                            if isinstance(f, dict) and f.get("name") not in bad_range]
        obj = plan.setdefault("objective", {})
        if obj.get("terms"):
            obj["terms"] = [t for t in obj["terms"]
                            if isinstance(t, dict) and t.get("feature") not in bad_range]
        for _key in ("guardrails", "feature_to_param"):
            if plan.get(_key):
                plan[_key] = [x for x in plan[_key]
                              if isinstance(x, dict) and x.get("feature") not in bad_range]
        if not plan["features"]:
            print("         ⛔ 所有特征都被剔除 → 形状项为空，搜索将退化为纯误差")

    feats = plan.get("features") or plan.get("signature") or []
    if feats:
        ok = sum(1 for f in feats if isinstance(f, dict) and isinstance(f.get("expr"), dict))
        print(f"         特征：{len(feats)} 条，其中 {ok} 条带可求值 expr")
        for f in feats[:8]:
            if isinstance(f, dict):
                mark = "✓" if isinstance(f.get("expr"), dict) else "·"
                print(f"           {mark} {f.get('name')} ｜ {f.get('where', '')}")
    plan = _ensure_iv_core_stages(plan, state.get("data_curves"))
    plan = _ensure_cv_stage_order(plan, state.get("data_curves"))
    plan = _ensure_cgs_rolloff(plan, state.get("data_curves"))
    plan = _ensure_s_stage_order(plan, ctx)
    plan = _ensure_switch_stages(plan, (ctx or {}).get("forced_switches"))
    plan = _enforce_domain_switches(plan, ctx)
    # 栅流折返只做提示（由 LLM 决定是否排进阶段表）
    _hint_ig_foldback(plan, _detect_ig_foldback(
        state.get("data_curves") or {}))
    plan = _apply_fixed_params(plan, (ctx or {}).get("fixed_params"))
    # ua 在阶段里但目标函数没有任何 ua 可约束特征时，按数据补 gm 压缩比
    plan = _ensure_ua_feature(plan, state.get("data_curves") or {})
    if plan.get("stage_order"):
        print(f"         实际顺序：{plan['stage_order']}")
    if plan.get("guardrails"):
        print(f"         护栏：{plan['guardrails']}")
    if (plan.get("objective") or {}).get("terms"):
        print(f"         目标项：{plan['objective']['terms']}")
    if plan.get("switches"):
        print(f"         开关建议：{plan['switches']}")
    if plan.get("metric_reading"):
        print("         指标预期（LLM 先验）：")
        for m in plan["metric_reading"][:4]:
            print(f"           · {m.get('metric')} ｜ {m.get('expect')}")

    # r45：特征可求值性检查——LLM 可能用不支持的 expr 原语或错误曲线键，
    # 导致 check 时大量特征恒为 None（exam_Q8：14 条定义仅 1 条可求值，
    # objective 会退化为纯误差）。不可求值的特征连同其目标项/护栏一起剔除。
    _fv = {}
    try:
        _fv = eval_features(plan, state.get("data_curves") or {})
        _bad = [n for n, v in _fv.items() if v is None]
        if _bad:
            print(f"         ⚠️ 特征不可求值 {len(_bad)}/{len(_fv)}：{_bad[:6]} → 剔除")
            _bs = set(_bad)
            plan["features"] = [f for f in (plan.get("features") or [])
                                if not (isinstance(f, dict) and f.get("name") in _bs)]
            _obj = plan.get("objective") or {}
            if _obj.get("terms"):
                _obj["terms"] = [t for t in _obj["terms"]
                                 if t.get("feature") not in _bs]
            plan["guardrails"] = [g for g in (plan.get("guardrails") or [])
                                  if g.get("feature") not in _bs]
        elif _fv:
            print(f"         ✅ 特征可求值 {len(_fv)}/{len(_fv)}")
    except Exception as _e:
        print(f"         ⚠️ 特征可求值性检查失败：{type(_e).__name__}: {_e}")

    # r62：目标-数据一致性——LLM 手算/读表可能把 target 写错（如 SS 100 vs
    # 数据 70、总宽 0.2mm vs 1.2mm）。用数据侧求值校验，偏差超阈值改用数据值。
    plan = _check_objective_targets(plan, state.get("data_curves") or {})

    # r50：plan 阶段落一份轻量快照，前端在 check 之前也能显示
    # 「LLM 定义的特征（名称/用途）」与阶段表（数值等 check 后补）。
    # r63：同时写入数据侧特征值（feature_baseline），让前端在 plan 阶段就能
    # 看到「数据值」；模型值仍等 check。
    _fb = {k: v for k, v in (_fv or {}).items() if v is not None}
    try:
        _pf = _ROOT_DIR / "checkpoints" / f"_plan_{ctx['project']}.json"
        _pf.parent.mkdir(exist_ok=True)
        _pf.write_text(json.dumps({
            "plan": {"features": plan.get("features") or [],
                     "stage_order": plan.get("stage_order") or [],
                     "objective": plan.get("objective") or {},
                     "guardrails": plan.get("guardrails") or [],
                     # 兜底恢复需要完整的结构，否则 switches 丢失 →
                     # gatemod/rdsmod 回默认 0，IG/access 阶段失效。
                     "switches": plan.get("switches") or {},
                     "param_bounds": plan.get("param_bounds") or [],
                     "feature_to_param": plan.get("feature_to_param") or [],
                     "signature": plan.get("signature") or []},
            "feature_baseline": _fb,
            "_note": "计划已生成（数据值已算，模型值等待 check）",
        }, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
    _ret = {"plan": plan, "feature_baseline": _fb}
    if plan.pop("_objective_revised", False):
        _ret["best_loss"] = None
        print("         [plan] loss 口径已变化 → best_loss 重置"
              "（best 判定暂按 err）")
    return _ret


async def health_node(state: AgenticState, runtime: Runtime) -> dict:
    """Phase 1：读开关、跑基线、验证仿真可信性。"""
    ctx = runtime.context
    mcp: McpClient = ctx["mcp"]
    if not _quiet_mode():
        print("[health] Phase 1 · 模型体检")
    # 恢复运行不重测基线/可信性（prepare 已回读校验参数）。只把 plan
    # 的开关重新落到模型并回读——prepare 只应用 forced 开关，plan 的
    # rdsmod/gatemod 等仍需要在这里应用，否则模型状态与断点不一致。
    if state.get("resumed") and state.get("baseline") and state.get("switches"):
        plan_sw = _merge_forced_switches(
            (state.get("plan") or {}).get("switches") or {},
            ctx.get("forced_switches"))
        await apply_switches(mcp, ctx, plan_sw)
        switches = {}
        for p in switch_params():
            switches[p] = await mcp.getp(ctx, p)
        if not _quiet_mode():
            print("[health] 沿用保存的基线/可信性（跳过重测）")
            print(f"         开关（应用后回读）={switches}")
        return {"switches": switches,
                "baseline": state.get("baseline"),
                "trusted": bool(state.get("trusted", True)),
                "status": "running"}
    # 读全部效应开关的当前值（清单来自知识库，不手写）
    before = {}
    for p in switch_params():
        before[p] = await mcp.getp(ctx, p)
    print(f"         开关（应用前）={before}")
    # 开关由 plan 决定（LLM 用自己的内禀知识判断该开哪些效应）
    plan_sw = _merge_forced_switches(
        (state.get("plan") or {}).get("switches") or {},
        ctx.get("forced_switches"))
    res = await apply_switches(mcp, ctx, plan_sw)
    if res["applied"]:
        print(f"         plan 要求 → {res['applied']}")
    if res["rejected"]:
        print(f"         ⚠️ 无法识别的开关（已忽略）：{res['rejected']}")

    # ⭐ 应用后必须【回读】：state 里要存「实际生效」的值，而不是「写之前」的值。
    # set_param 可能被静默忽略（CHARTER §5.1.4）。不回读会让 state 与模型失同步：
    # decide 的 prompt 显示 rdsmod=0 而模型实际是 1，LLM 会误判「源漏电阻没开」。
    switches = {}
    mismatch = []
    for p in switch_params():
        v = await mcp.getp(ctx, p)
        switches[p] = v
        want = (res.get("applied") or {}).get(p)
        if want is not None:
            try:
                _bad = (v is None or round(float(v)) != int(want))
            except (TypeError, ValueError):
                _bad = True
            if _bad:
                mismatch.append(f"{p}(要求 {want} / 实际 {v})")
    print(f"         开关（应用后回读）={switches}")
    if mismatch:
        print(f"         ⚠️ 开关未生效：{', '.join(mismatch)}")
    # r47：初模阶段只仿本域——health 的基线/可信性只测主源域，
    # 其他域等到进入该域时再做（域基线在 decide 中按域补记）。
    _main_dom = ((ctx.get("source_domains") or {}).get(ctx.get("source") or "")
                 or "iv")
    # r83：IG 独立成域后，主域只含 Id 页；基线必须把 IG 一起测，
    # 否则 IG 初值候选与基线不可比（IG 页误差不在同一聚合里）。
    _eval_doms = _init_eval_domains(ctx, _main_dom)
    print(f"         基线域（主域{' + ig' if 'ig' in _eval_doms else ''}）："
          f"{sorted(_eval_doms)}")
    # r87：Id 页线性 + IG 页对数误差合并（IG 线性误差会被大电流点主导）
    agg, per = await _eval_with_ig_log(mcp, ctx, state.get("dataset_profile"),
                                       _eval_doms, "health_base")
    print(f"         基线聚合={agg}  分页={per}")
    # 仿真可信性：改一个已知有效参数，误差必须变化
    u0 = await mcp.getp(ctx, "u0")
    trusted = False
    if u0:
        await mcp.setp(ctx, "u0", u0 * 1.2)
        agg2, _ = await _eval_with_ig_log(
            mcp, ctx, state.get("dataset_profile"), _eval_doms, "health_u0x12")
        await mcp.setp(ctx, "u0", u0)
        trusted = agg2 is not None and agg is not None and abs(agg2 - agg) > 1e-6
        print(f"         可信性：u0×1.2 → {agg2}（{'✅ 变化' if trusted else '❌ 逐位不变，查 messages.log'}）")
    if os.environ.get("AGENTIC_GAN_FORCE_UNTRUSTED"):
        trusted = False
        print("         [注入] AGENTIC_GAN_FORCE_UNTRUSTED=1 → 强制 trusted=False（验证终止分支）")
    return {"switches": switches, "baseline": {"agg": agg, "per_page": per},
            "trusted": trusted,
            "status": "running" if trusted else "abort"}

