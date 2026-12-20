# -*- coding: utf-8 -*-
"""执行核心：评估、J、搜索、护栏、特征、工具函数（从 agentic_gan.py 拆出，行为不变）。

单向依赖：节点（agentic_gan.py）→ 本模块。本模块不引用节点函数。
"""
from __future__ import annotations

import asyncio
import collections
import copy
import hashlib
import json
import math
import operator
import os
import pathlib
import re
import subprocess
import sys
import time

from langchain_anthropic import ChatAnthropic
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from agentic_pkg.state import AgenticState, AgenticContext
from agentic_pkg.prompts import (DECIDE_METRIC_HINT, PLAN_PROMPT, PICK_PROMPT, DECIDE_PROMPT)
from agentic_pkg.config import (AGENT_VERSION, VM_TARGET, VM_SSH_KEY, VM_MCP_URL,
                                cfg, _quiet_mode, _load_env_file, _ENV_ORIGIN, BUDGET, _EXPLORE_MAX)
from agentic_pkg.mcp import McpClient
from agentic_pkg.curves import (parse_error, _pulse_wave_pwl, load_curves, build_curve_digest,
                                _interp, rms_errors_by_page, _page_of_curve,
                                _domain_of_page, _is_iv_current)
_PKG_DIR = pathlib.Path(__file__).resolve().parent
_MOD_DIR = _PKG_DIR.parent          # modules/gan（knowledge/ 等）
_ROOT_DIR = _MOD_DIR.parent         # 开源包根（checkpoints/ tools/ 等）

from agentic_pkg.knowledge import (kb_params, param_catalog_for_llm, _load_combo_doc, load_combos,
                                   _coupling_hint_text, _families_from_facts, reference_order,
                                   _domain_of_stage, DOMAIN_PARAMS, _domain_of_params, desc_of)

__all__ = [
    '_ACTIVE_CTX',
    '_JOURNAL_SEQ',
    '_mcp_log',
    '_j',
    '_consume_control',
    '_TOKEN_STATS',
    '_THINK_ON',
    '_THINK_OFF',
    '_llm',
    '_record_usage',
    '_token_report',
    '_ask',
    '_EQUATIONS_CACHE',
    '_equations_doc',
    '_equations_text',
    'get_equations',
    'get_parameters',
    '_ask_with_tools',
    '_LOG_CHARS',
    '_text_of',
    '_prefix_lines',
    '_thinking_of',
    '_repair_json_brackets',
    '_drop_extra_close',
    'extract_json',
    'JAC_METRIC_GLOSSARY',
    '_KB_BOUNDS',
    'kb_bounds',
    '_SEARCH_BOUNDS',
    'set_search_bounds',
    '_SEARCH_NOMINAL',
    'set_search_nominal',
    '_extend_search_bounds',
    'bounds_for',
    '_compact_facts',
    '_clip',
    '_clip_domain',
    'expand_window',
    '_BASE_VIOLATIONS',
    'set_base_violations',
    'evaluate_point',
    'joint_grid_search',
    'data_scales',
    'load_data_vec',
    'compute_projection',
    '_pick_source',
    '_obs_domains',
    '_jac_cache_key',
    '_spar_data_vec',
    '_data_vec_for_domains',
    '_pick_sources',
    'export_vec',
    'compute_group_jacobian',
    '_norm',
    'switches_fingerprint',
    'param_reach',
    'select_independent',
    '_DATA_PATH_GLOBAL',
    '_CURVES_CACHE',
    '_ZERO_SCALE_CACHE',
    '_data_curves_cached',
    '_vds_of',
    '_curve_end',
    '_curve_peak',
    '_cv_vdsat_fit',
    '_zero_scale',
    '_PARAM_CACHES',
    '_INVALIDATE_MAP',
    '_CACHE_EMPTY',
    'invalidate',
    '_probe_domains',
    'probe_candidates',
    'cross_validate',
    '_ig_log_stats',
    '_gate_page_worst',
    '_domain_gate',
    '_domain_complete',
    '_outside_plan_window',
    '_step_base',
    'scan_coupling_groups',
    '_feature_improvement',
    'bounded_pattern_search',
    '_ensure_data_on_vm',
    'switch_params',
    'ig_param_group',
    '_SWITCH_COMPANIONS',
    '_switch_companions',
    '_merge_forced_switches',
    '_drop_forced_switches',
    'apply_switches',
    '_sync_vm_tools',
    '_model_name_from_card',
    '_device_geometry_from_data',
    '_rewrite_card_geometry',
    '_apply_device_to_card',
    '_vm_project_exists',
    '_vm_file_exists',
    '_generate_project',
    '_geometry_summary',
    '_to_number',
    '_device_fingerprint',
    '_parse_kv',
    '_parse_p_axis',
    '_compact_values',
    '_sparam_facts',
    '_CV_CATEGORIES',
    '_cv_from_category',
    '_classify_group',
    '_vector_layout',
    'read_dataset_facts',
    '_pulse_page_and_grid',
    '_pulse_setup',
    '_pulse_parse_printtr0',
    '_pulse_errors',
    '_sp_page_specs',
    'merge_profiles',
    '_merged_profile',
    'curve_page_map',
    '_sp_norm_cond',
    '_spar_pages_text',
    '_spar_pages',
    '_sp_metrics',
    'load_sparam',
    'prior_text',
    '_load_plan_snapshot',
    '_BACKUP_KEEP',
    '_BACKUP_EVERY',
    '_LAST_BACKUP',
    '_dump_live',
    '_linear_region_ron',
    '_kb_ref_numeric',
    '_u0_from_lowvd_idvg',
    '_calibrate_u0_by_sim',
    'EXEMPT_DEV',
    'EXEMPT_MIN_MAG',
    '_apply_objective_exemption',
    '_vgs_at_current',
    '_voff_multi_method',
    '_ensure_vth_feature',
    '_ensure_ua_feature',
    '_ensure_iv_core_stages',
    '_ensure_cv_stage_order',
    '_switch_off',
    '_s_stage_group',
    '_ensure_s_stage_order',
    '_check_objective_targets',
    '_hint_ig_foldback',
    '_ensure_switch_stages',
    '_enforce_domain_switches',
    '_apply_fixed_params',
    '_ensure_cgs_rolloff',
    '_dibl_shape',
    '_dibl_eta0',
    '_cgs_step_mid',
    '_subthreshold_swing',
    'activation_inits',
    'STAGES',
    'DOMAIN_SHARED',
    'domain_order',
    '_dom_of_param',
    '_PAGE_PARAM_HINTS',
    '_page_diagnostics',
    '_domain_diagnostics',
    '_has_ig_data',
    '_init_eval_domains',
    '_export_curves_for',
    '_init_guard_violations',
    '_ig_log_from_curves',
    '_ig_log_err',
    '_eval_with_ig_log',
    '_best_scope_global',
    '_global_err_estimate',
    '_s_root_cause_hint',
    '_detect_ig_foldback',
    '_effect_evidence',
    '_domain_profile',
    '_WARNED_STAGE_DROP',
    '_order_stages_by_domain',
    '_filter_start_domain',
    '_dedup_stages',
    'effective_stages',
    '_LEGACY_DOMAIN_ORDER',
    '_stage_table_sig',
    '_remap_stage_indices',
    '_parse_revise_order',
    '_remap_visited_tables',
    '_fix_merged_visited',
    '_merge_effective_groups',
    '_refine_params',
    '_curve_pts',
    'curve_eval',
    'feature_eval',
    '_rule_ok',
    'eval_features',
    'eval_features_detailed',
    '_drop_negative_iv',
    'mixed_errors_by_page',
    'iv_pages_ignoring_neg',
    'page_residual_stats',
    'log_domain_errors',
    'log_curve_errors',
    'log_metrics_split',
    'cds_errors',
    'derivative_errors',
    'param_sanity_report',
    'curve_coverage',
    '_SUBTH_CFG',
    '_subth_config',
    '_subth_params',
    '_vth_estimate',
    'eval_objective',
    '_GUARD_WARNED',
    '_warn_inconsistent',
    'eval_guardrails',
    '_verdict',
    '_read_xlsx_sheets',
    'parse_qa_xlsx',
]


_ACTIVE_CTX = None

_JOURNAL_SEQ: dict[str, int] = {}

def _mcp_log(tool: str, args, result, elapsed: float, status: str = "ok") -> None:
    """r68：完整 MCP 调用记录（工具名/参数/返回/耗时/时间戳）。

    写入 checkpoints/mcp_calls_<project>.jsonl；AGENTIC_GAN_MCP_LOG=0 可关闭。
    与 _j 的摘要不同：这里保留完整 args/result，供提交“MCP 调用记录”。
    """
    try:
        if os.environ.get("AGENTIC_GAN_MCP_LOG") == "0":
            return
        ctx = _ACTIVE_CTX or {}
        proj = ctx.get("project") or "unknown"
        p = (_ROOT_DIR
             / "checkpoints" / f"mcp_calls_{proj}.jsonl")
        p.parent.mkdir(parents=True, exist_ok=True)
        rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"),
               "project": proj, "tool": tool, "args": args or {},
               "status": status, "elapsed_s": round(elapsed, 3),
               "result": result}
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    except Exception:
        pass

def _j(typ: str, **kw) -> None:
    try:
        ctx = _ACTIVE_CTX or {}
        proj = ctx.get("project") or "unknown"
        p = (_ROOT_DIR
             / "checkpoints" / f"journal_{proj}.jsonl")
        p.parent.mkdir(parents=True, exist_ok=True)
        seq = _JOURNAL_SEQ.get(proj)
        if seq is None:
            seq = sum(1 for _ in open(p, encoding="utf-8")) if p.exists() else 0
        seq += 1
        _JOURNAL_SEQ[proj] = seq
        rec = {"seq": seq, "ts": time.strftime("%H:%M:%S"), "type": typ}
        for k, v in kw.items():
            try:
                json.dumps(v)
                rec[k] = v
            except Exception:
                rec[k] = str(v)[:500]
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass

def _consume_control() -> dict:
    """读取一次性人工控制指令（checkpoints/_control.json），读后删除。

    action:
      pause      → 在安全点暂停（live/state 已落盘，可从状态恢复后退出）
      stop_best  → 恢复历史最优参数并直接进入 QA/交付
    """
    p = _ROOT_DIR / "checkpoints" / "_control.json"
    if not p.exists():
        return {}
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        p.unlink()
        # 过期指令（>10 分钟）忽略：避免旧进程时代写入的文件被新进程误触发
        ts = d.get("ts") if isinstance(d, dict) else None
        if isinstance(ts, (int, float)) and (time.time() - ts) > 600:
            print(f"[control] 指令已过期（{time.time() - ts:.0f}s），忽略：{d}")
            return {}
        print(f"[control] 收到人工指令：{d}")
        return d if isinstance(d, dict) else {}
    except Exception as e:
        print(f"[control] 控制文件解析失败（忽略）：{e}")
        try:
            p.unlink()
        except Exception:
            pass
        return {}

_TOKEN_STATS = {"calls": 0, "input": 0, "output": 0}

_THINK_ON = {"type": "enabled"}

_THINK_OFF = {"type": "disabled"}

def _llm(thinking: bool = False):
    """thinking 由调用方决定：plan / decide 显式开启，pick 等关闭。

    实测（DeepSeek V4.1-Flash）：同一问题 thinking 开时输出 902 token / 6.9 s，
    关时 79 token / 1.6 s；且 thinking 与正文共享 max_tokens，极易挤掉正文。
    plan 与 decide 都需要归纳推理，因此两点显式传 True。
    """
    return ChatAnthropic(
        model=os.environ.get("AGENTIC_GAN_LLM_MODEL") or os.environ.get("ANTHROPIC_MODEL", "deepseek-flash"),
        base_url=os.environ.get("AGENTIC_GAN_LLM_BASE_URL") or os.environ.get("ANTHROPIC_BASE_URL"),
        api_key=os.environ.get("AGENTIC_GAN_LLM_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"),
        max_tokens=int(cfg("llm", "max_tokens", default=32768)),
        thinking=_THINK_ON if thinking else _THINK_OFF,
        timeout=600)

def _record_usage(resp, tag: str = "") -> None:
    """累计用量；stop_reason=max_tokens 时显式报错，避免静默截断。

    ⚠️ 调用顺序：必须先落盘/打印（_j、_dump_llm_raw、流式输出），再调用本函数。
    截断时这里直接抛错——放在记录之前会把已生成的部分内容丢掉（2026-12-18
    实测：plan 的 49k 输出被截断且未留下任何样本）。
    """
    u = getattr(resp, "usage_metadata", None) or {}
    _TOKEN_STATS["calls"] += 1
    _TOKEN_STATS["input"] += int(u.get("input_tokens") or 0)
    _TOKEN_STATS["output"] += int(u.get("output_tokens") or 0)
    meta = getattr(resp, "response_metadata", None) or {}
    if meta.get("stop_reason") == "max_tokens":
        raise RuntimeError(
            f"[{tag}] LLM 输出被 max_tokens 截断（已用 {u.get('output_tokens')} token），"
            "需要提高上限或缩短要求")

def _dump_llm_raw(tag: str, thinking: str, output: str) -> None:
    """AGENTIC_GAN_LLM_RAW=1 时把完整思考/正文落盘（截断分析用）。"""
    if os.environ.get("AGENTIC_GAN_LLM_RAW") != "1":
        return
    try:
        d = _ROOT_DIR / "checkpoints"
        d.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        (d / f"llm_raw_{tag}_{ts}.txt").write_text(
            "=== THINKING ===\n" + (thinking or "")
            + "\n\n=== OUTPUT ===\n" + (output or ""), encoding="utf-8")
    except Exception:
        pass

def _token_report() -> str:
    s = _TOKEN_STATS
    return (f"LLM 调用 {s['calls']} 次，输入 {s['input']} token，"
            f"输出 {s['output']} token，合计 {s['input'] + s['output']}")

# 已被 _ask_stream 逐块打印过的响应 id（上层不再重复打印整段）
_STREAMED_IDS: set = set()

async def _ask(msgs, *, thinking: bool = False, tag: str = ""):
    # 硬超时：ChatAnthropic 自己的 timeout 只管单次 HTTP 请求，
    # 实测出现过 37 分钟无响应（SDK 重试 / 流挂起）。这里再包一层。
    tmo = float(cfg("llm", "timeout_s", default=300))
    resp = await asyncio.wait_for(_llm(thinking).ainvoke(msgs), timeout=tmo)
    # 先记录/落盘，再检查截断（否则截断前的内容全丢）
    try:
        _th, _tx = _thinking_of(resp.content), _text_of(resp.content)
        _j("llm", tag=tag, thinking=_th[:3000], output=_tx[:5000])
        _dump_llm_raw(tag, _th, _tx)
    except Exception:
        pass
    _record_usage(resp, tag)
    return resp


def _chunk_parts(chunk) -> tuple[str, str]:
    """从流式 chunk 提取 (thinking 增量, 正文增量)。

    Anthropic 流事件的 content 块可能是 {"type": "thinking"/"text", ...}
    或增量块 {"type": "thinking_delta"/"text_delta", ...}，两种都兼容。
    """
    th, tx = "", ""
    c = getattr(chunk, "content", None)
    if isinstance(c, str):
        tx = c
    elif isinstance(c, list):
        for b in c:
            if not isinstance(b, dict):
                continue
            t = b.get("type")
            if t in (None, "thinking", "thinking_delta") and b.get("thinking"):
                th += str(b["thinking"])
            if t in (None, "text", "text_delta") and b.get("text"):
                tx += str(b["text"])
    return th, tx


class _ThinkingTooLong(RuntimeError):
    pass


async def _ask_stream(msgs, *, thinking: bool = False, tag: str = "",
                      tools=None, tool_choice=None):
    """流式 LLM 调用（后台能力）：累积/熔断/落盘，**不逐段打印**。

    显示保持旧逻辑：调用方（plan/decide 节点）在每轮结束时集中打印一次
    思考/正文；工具轮默认不打印。流式只负责：
    · 所有轮（含工具轮）可流式（传入 tools 时内部 bind_tools，聚合 chunk
      带 tool_calls，可直接喂给 _ask_with_tools 的循环）；
    · 截断时内容不丢（raw 落盘，可配合 AGENTIC_GAN_LLM_RAW=1）；
    · thinking 超长熔断：超过 AGENTIC_GAN_THINKING_CHAR_LIMIT（默认 0=不熔断）
      立即中断，并以 thinking=disabled 重试一次。
    """
    th_limit = int(os.environ.get("AGENTIC_GAN_THINKING_CHAR_LIMIT", "0") or 0)
    log_limit = int(os.environ.get("AGENTIC_GAN_STREAM_LOG_CHARS", "20000") or 0) or 10**9
    tmo = float(cfg("llm", "timeout_s", default=300))

    def _model(_thinking: bool):
        m = _llm(_thinking)
        if not tools:
            return m
        # ⚠️ thinking 开启时 Anthropic 协议不支持 tool_choice 强制调用，
        # langchain_anthropic 会静默丢弃强制项（只给一条 warning）——所以
        # 强制提交轮必须 thinking=False（见 _ask_with_tools 的 submit_name）。
        if tool_choice:
            return m.bind_tools(tools, tool_choice=tool_choice)
        return m.bind_tools(tools)

    async def _run(_thinking: bool, _tag: str):
        # 思考/正文流式进入日志 → webui SSE 按事件分流到「思考栏/输出栏」。
        # AGENTIC_GAN_STREAM_LOG_CHARS（默认 20000，按轮独立）之后的增量只
        # 累积不打印——节点行不会被思考淹没，完整内容仍在 raw/journal。
        total = None
        buf_t, buf_x = "", ""
        th_chars = 0
        line_t, line_x = "", ""
        async for chunk in _model(_thinking).astream(msgs):
            total = chunk if total is None else total + chunk
            th, tx = _chunk_parts(chunk)
            if th:
                th_chars += len(th)
                line_t += th
                buf_t += th
                if len(buf_t) <= log_limit and len(line_t) >= 300:
                    # 按字数攒段输出（不按换行逐行刷）：思考栏每行是一段
                    # 可读文本，而不是「或者用 / 再看」这类两三字碎片。
                    print("         [思考] " + line_t.replace(chr(10), " ").strip())
                    line_t = ""
            if tx:
                line_x += tx
                buf_x += tx
                if len(buf_x) <= log_limit and len(line_x) >= 300:
                    print("         [正文] " + line_x.replace(chr(10), " ").strip())
                    line_x = ""
            if th_limit and th_chars > th_limit:
                raise _ThinkingTooLong(th_chars)
        if line_t.strip() and len(buf_t) <= log_limit:
            print("         [思考] " + line_t.replace(chr(10), " ").strip())
        if line_x.strip() and len(buf_x) <= log_limit:
            print("         [正文] " + line_x.replace(chr(10), " ").strip())
        return total or _model(_thinking).invoke(msgs), buf_t, buf_x

    try:
        resp, th_all, tx_all = await asyncio.wait_for(_run(thinking, tag), timeout=tmo)
    except _ThinkingTooLong as e:
        print(f"         ⚠️ thinking 超长熔断（{e} 字符）→ 关闭 thinking 重试")
        resp, th_all, tx_all = await asyncio.wait_for(
            _run(False, tag + "_nothink"), timeout=tmo)
    if resp is not None:
        _STREAMED_IDS.add(id(resp))
        try:
            _j("llm", tag=tag, stream=True,
               thinking=(th_all or "")[:3000], output=(tx_all or "")[:5000])
            _dump_llm_raw(tag, th_all or "", tx_all or "")
        except Exception:
            pass
        try:
            _record_usage(resp, tag)
        except RuntimeError:
            if os.environ.get("AGENTIC_GAN_LLM_RAW") == "1":
                print("         （截断前的思考/正文已落盘至 checkpoints/llm_raw_*.txt）")
            raise
    return resp

_EQUATIONS_CACHE = None

def _equations_doc() -> dict:
    """读取 knowledge/equations.json（带缓存），供亚阈参数推导等复用。"""
    global _EQUATIONS_CACHE
    if _EQUATIONS_CACHE is None:
        p = (_MOD_DIR
             / "knowledge" / "equations.json")
        try:
            _EQUATIONS_CACHE = json.loads(
                p.read_text(encoding="utf-8")).get("equations") or {}
        except Exception:
            _EQUATIONS_CACHE = {}
    return _EQUATIONS_CACHE

def _equations_text(params: str) -> str:
    global _EQUATIONS_CACHE
    if _EQUATIONS_CACHE is None:
        p = (_MOD_DIR
             / "knowledge" / "equations.json")
        try:
            _EQUATIONS_CACHE = json.loads(
                p.read_text(encoding="utf-8")).get("equations") or {}
        except Exception:
            _EQUATIONS_CACHE = {}
    names = [x.strip().lower() for x in
             str(params).replace("，", ",").split(",") if x.strip()]
    out = []
    for n in names:
        items = _EQUATIONS_CACHE.get(n)
        if not items:
            out.append(f"{n}: （知识库无该参数方程）")
            continue
        for it in items:
            out.append(
                f"[{n}.{it.get('id')}] {it.get('mechanism')}\n"
                f"  expr: {it.get('expr')}\n"
                f"  affects: {', '.join(it.get('affects') or [])}\n"
                f"  couples: {', '.join(it.get('couples') or [])}\n"
                f"  src: asmhemt.va:{','.join(map(str, it.get('lines') or []))}")
    return "\n".join(out) or "（无结果）"

@tool
def get_equations(params: str) -> str:
    """查询 ASM-HEMT 参数方程与耦合关系。

    params 用逗号分隔，例如 "u0,rsc,vsat"。返回每个参数的方程、影响的曲线
    特征（affects），以及与之强耦合的参数（couples）。当你不确定某参数该往
    哪个方向调、调多少，或怀疑两个参数共线（互相补偿）时，先调用它。
    """
    return _equations_text(params)

@tool
def get_parameters(names: str = "", group: str = "", keyword: str = "",
                   limit: int = 20) -> str:
    """查询 ASM-HEMT 参数知识库（默认值/范围/单位/数据来源）。

    names 用逗号分隔参数名（优先）；group 按分组过滤；keyword 匹配描述。
    返回 JSON 列表，最多 limit 条（上限 50）。plan 目录已过滤，缺参数时用它查。
    """
    import json as _json
    kb = kb_params()
    want = {x.strip() for x in str(names or "").split(",") if x.strip()}
    lim = max(1, min(int(limit or 20), 50))
    out = []
    for n, p in kb.items():
        if want and n not in want:
            continue
        if group and str(p.get("group")) != str(group):
            continue
        if keyword and str(keyword).lower() not in str(p.get("desc") or "").lower():
            continue
        ext = p.get("extraction") or {}
        out.append({
            "name": n, "desc": desc_of(p), "unit": p.get("unit"),
            "default": p.get("default"), "lo": p.get("lo"), "hi": p.get("hi"),
            "group": p.get("group"), "is_switch": bool(p.get("is_switch")),
            "data": ext.get("data"), "method": ext.get("method"),
        })
        if len(out) >= lim:
            break
    return _json.dumps(out, ensure_ascii=False)

async def _ask_with_tools(msgs, tools, *, tag: str = "", max_rounds: int = 3,
                          thinking: bool = False, verbose: bool = False,
                          submit_name: str | None = None):
    """带工具调用的 LLM 询问：最多 max_rounds 轮工具往返。

    给定 submit_name（如 plan 的 submit_plan）时启用「先思考、后交卷」的固定流程：
    1) 思考/工具轮只挂查询类工具（不含 submit 工具），thinking 开启；
    2) 模型不再调用工具（或工具轮用完）后，固定追加一轮提交——
       thinking 关闭、只挂 submit 工具并强制 tool_choice，由模型把结论
       按 input_schema 填成工具参数。纯文本回答永远不算提交。
    提交轮必须关 thinking：Anthropic 协议下 thinking 与强制 tool_choice
    不兼容（langchain 会静默丢弃强制项）。

    未给定 submit_name 时保持旧行为：工具轮用完即要求纯文本 JSON。
    """
    from langchain_core.messages import ToolMessage, HumanMessage
    convo = list(msgs)

    def _tname(t):
        return getattr(t, "name", None) or (t.get("name") if isinstance(t, dict) else None)

    _tool_map = {_tname(t): t for t in tools}
    _submit = _tool_map.get(submit_name) if submit_name else None
    if submit_name and _submit is None:
        raise ValueError(f"submit_name={submit_name} 不在 tools 列表中")
    # 思考轮不挂提交工具：提交只能发生在固定的提交轮。
    _think_tools = ([t for t in tools if _tname(t) != submit_name]
                    if submit_name else tools)

    async def _force_submit() -> dict:
        # 提交轮没有 thinking（强制 tool_choice 与 thinking 不兼容），因此要求
        # 模型把上一轮正文里的草稿「原样」抄进工具参数，避免在无推理状态下
        # 重写表达式（实测过：单位/符号/操作数顺序在重写时被写坏）。
        _zh = (os.environ.get("AGENTIC_GAN_PROMPT_LANG", "zh")
               .strip().lower() != "en")
        _msg = (
            f"现在必须调用 `{submit_name}` 工具提交最终 plan。"
            "请把你在上一轮正文里写出的 **plan JSON 草稿原样复制**到工具参数中——"
            "表达式、符号、单位、目标值都不得重算或改写；补齐所有 required 字段。"
            "不要用纯文本回答，也不要输出工具调用标记。"
            if _zh else
            f"You must now call the `{submit_name}` tool to submit the final plan. "
            "**Copy the plan JSON draft from your previous message verbatim** into "
            "the tool arguments — do not recompute or rewrite expressions, signs, "
            "units, or targets; fill every required field of the input_schema. "
            "Do not answer in plain text and do not emit tool-call markup as text.")
        convo.append(HumanMessage(content=_msg))
        resp = await _ask_stream(
            convo, thinking=False, tag=f"{tag}_submit", tools=[_submit],
            tool_choice={"type": "tool", "name": submit_name})
        for tc in (getattr(resp, "tool_calls", None) or []):
            if tc.get("name") == submit_name:
                args = tc.get("args") or {}
                _j("plan_submit", plan=args)      # 提交的完整 plan 落 journal
                return {"submitted": args}
        raise RuntimeError(f"[{tag}] 模型未调用 {submit_name} 提交结果")

    for _r in range(max_rounds):
        # 工具轮也流式：思考逐段进日志/SSE（截断时内容不丢、前端实时可见）。
        # 记录/落盘/截断检查都在 _ask_stream 内部完成。
        resp = await _ask_stream(convo, thinking=thinking,
                                 tag=f"{tag}_r{_r}", tools=_think_tools)
        tcs = getattr(resp, "tool_calls", None) or []
        if not tcs:
            if submit_name:
                convo.append(resp)      # 思考结束：作为历史保留，进入提交轮
                return await _force_submit()
            return resp
        convo.append(resp)
        for tc in tcs:
            name, args = tc.get("name"), (tc.get("args") or {})
            _t = _tool_map.get(name)
            try:
                out = _t.invoke(args) if _t else f"未知工具：{name}"
            except Exception as e:
                out = f"工具执行失败：{type(e).__name__}: {e}"
            _what = (f"查方程 {args.get('params')}" if name == "get_equations"
                     else f"查参数库 {args}")
            _stage = (tag.split("_")[0] if tag else "") or "tool"
            print(f"         [{_stage}] 📖 {_what}")
            convo.append(ToolMessage(content=str(out),
                                     tool_call_id=tc.get("id") or name))
    if submit_name:
        return await _force_submit()
    # 工具轮用完：不再挂工具，强制出最终 JSON。
    # DeepSeek 在没有 bind_tools 的轮次会把工具调用写成 DSML 文本
    # （`<｜｜DSML｜｜ invoke ...>`），extract_json 拿不到 JSON → 整份 plan 丢弃。
    # 显式声明工具已关闭，要求只输出 JSON。
    # 最后一轮用流式：长 JSON 截断时已生成部分不丢，webui 也能实时看到。
    convo.append(HumanMessage(content=(
        "工具调用已结束，本轮不再提供任何工具。"
        "请直接输出最终 JSON，不要输出工具调用标记（如 DSML / invoke / tool_call）。")))
    resp = await _ask_stream(convo, thinking=thinking, tag=f"{tag}_final")
    return resp

_LOG_CHARS = int(os.environ.get("AGENTIC_GAN_LOG_CHARS", "0") or 0)  # 0 = 不截断

def _text_of(content) -> str:
    """ChatAnthropic 可能返回 list（thinking + text）；取所有非空 text 块。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for c in content:
            if isinstance(c, dict):
                t = c.get("text")
                if isinstance(t, str) and t.strip():
                    texts.append(t)
        if texts:
            return chr(10).join(texts)
        return "".join(str(c) for c in content)
    return str(content)

def _prefix_lines(text: str, prefix: str) -> str:
    """给多行文本的每一行都加前缀。

    WebUI 按行分流（`[思考]`→思考栏、`[正文]`→输出栏）。如果只给第一行加标记，
    后续行会被当成普通日志落进节点栏 —— 看起来就像"思考和输出是空的"。
    """
    return prefix + ("\n         " + prefix).join(text.split("\n"))

def _thinking_of(content) -> str:
    """提取 thinking 块（Kimi K3 的推理内容），没有则返回空串。"""
    if not isinstance(content, list):
        return ""
    parts = []
    for c in content:
        # r32：DeepSeek（Anthropic 兼容端点）在“无工具调用”轮次返回的 thinking 块
        # 只有 {signature, thinking}，**缺少 type 字段**（带工具轮次才有 type）。
        # 只认 type=="thinking" 会把这部分推理全部丢掉（日志/前端看不到思考链）。
        if isinstance(c, dict) and ("thinking" in c) and                 c.get("type") in (None, "thinking"):
            t = c.get("thinking")
            if isinstance(t, str) and t.strip():
                parts.append(t)
    return chr(10).join(parts)

def _repair_json_brackets(s: str) -> str:
    """修复 LLM 常见的括号不平衡（多余/缺失的 } 或 ]）。

    只在字符串外生效（字符串内的括号不动）：多余的闭合括号直接丢弃，
    未闭合的在末尾补齐。返回修复后的字符串；合法性仍由 json.loads 判定。
    背景（exam_Q8）：`ron_lin` 的 expr 嵌套后多写了一个 `}`（`}}}` 应为 `}}`），
    整份 plan 的 14 条特征、阶段表与护栏全部被丢弃，回退默认后只剩 1 条特征。
    """
    out, stack = [], []
    in_str, esc = False, False
    for ch in s:
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
        elif ch in "{[":
            stack.append(ch)
            out.append(ch)
        elif ch in "}]":
            expect = "{" if ch == "}" else "["
            if stack and stack[-1] == expect:
                stack.pop()
                out.append(ch)
            # 多余的闭合：丢弃
        else:
            out.append(ch)
    while stack:
        out.append("}" if stack.pop() == "{" else "]")
    return "".join(out)

def _drop_extra_close(s: str, limit: int = 12,
                      rounds: int = 24) -> tuple[dict | None, int | None]:
    """修复「对象提前闭合」：某处多写了一个 }，导致下一行的 "key": 落在对象外。

    `_repair_json_brackets` 只能处理总量不平衡（多余的 } 直接丢弃）；本例
    总量是平衡的——前面多关一层、后面少关一层——只能靠解析器的报错位置定位：
    在报错位置之前从后往前尝试删掉一个字符串外的 }。

    2026-11-06 实测：一次 plan 里每个 feature 的 expr 行末都多一个 }（共 9 处）。
    旧实现要求「删一个就解析成功」，遇到多处错误全部失败 → 整份 plan 丢弃。
    现在改成：删除后若报错位置**前进**（e2.pos > epos）就接受该删除并继续下一轮，
    累积修复多处；最多 `rounds` 轮。
    """
    cur = s
    removed = None
    for _ in range(rounds):
        try:
            return json.loads(cur, strict=False), removed
        except json.JSONDecodeError as e:
            epos = e.pos
        cands = []
        in_str = esc = False
        for k, ch in enumerate(cur[:epos]):
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "}":
                    cands.append(k)
        if not cands:
            break
        best, best_k = None, None
        for k in cands[-limit:][::-1]:
            cand = cur[:k] + cur[k + 1:]
            try:
                return json.loads(cand, strict=False), k
            except json.JSONDecodeError as e2:
                if e2.pos > epos and best is None:
                    best, best_k = cand, k
        if best is None:
            # 没有让错误位置前进的候选：退而删除最近的 }，避免原地放弃
            best_k = cands[-1]
            best = cur[:best_k] + cur[best_k + 1:]
        cur, removed = best, best_k
    return None, None

def extract_json(text: str) -> dict:
    """从 LLM 输出里提取第一个 JSON 对象（容忍 thinking/代码块包裹）。

    解析失败时给出精确位置与上下文，而不是只丢一个 JSONDecodeError ——
    没有位置就没法判断是「模型写坏了」还是「被截断了」。
    """
    t = re.sub(r"```(?:json)?", "", text)
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j <= i:
        raise ValueError("no JSON object in response")
    body = t[i:j + 1]
    # strict=False：允许字符串值里出现未转义的控制字符（\n/\t）。
    # 实测（2026-11-05）plan 的 why_range 带真实换行，strict 模式
    # 直接判「Invalid control character」→ plan 失败 → 退回默认阶段表
    # （rdsmod=0）→ 电阻参数全部失效。LLM 输出容错必须放宽。
    try:
        return json.loads(body, strict=False)
    except json.JSONDecodeError as e:
        # 常见瑕疵 1：尾随逗号  {"a":1,}
        fixed = re.sub(r",\s*([}\]])", r"\1", body)
        if fixed != body:
            try:
                return json.loads(fixed, strict=False)
            except json.JSONDecodeError:
                pass
        # 常见瑕疵 2：括号不平衡（exam_Q8：expr 多一个 } → 整份 plan 被丢弃）
        repaired = _repair_json_brackets(fixed)
        if repaired != fixed:
            try:
                obj = json.loads(repaired, strict=False)
                print(f"         ⚠️ JSON 括号不平衡已修复（多处/少处闭合）")
                return obj
            except json.JSONDecodeError:
                pass
        # 常见瑕疵 3：对象提前闭合（特征的 expr
        # 行末多写一个 }，括号总量仍平衡，后续 "where" 落到对象外）。不修则
        # 整份 plan 变 {} → switches 丢失 → rdsmod=0/gatemod=0，基线回退。
        # 先试原文（fixed），再试括号再平衡版本——_repair_json_brackets 在
        # 多处「提前闭合」时可能先丢弃末尾的 }，反而破坏原文结构。
        for _cand in (fixed, repaired):
            obj, at = _drop_extra_close(_cand)
            if obj is not None:
                print(f"         ⚠️ JSON 多余闭合括号已修复（删除字符 {at}）")
                return obj
        raise ValueError(
            f"JSON 非法 @ 行 {e.lineno} 列 {e.colno}：{e.msg} | "
            f"上下文 {body[max(0, e.pos - 60):e.pos + 60]!r}")

JAC_METRIC_GLOSSARY = """\
## J 指标词典

J（雅可比矩阵，Jacobian）的形状是「输出点数 × 参数数」：
第 p 列表示「参数 p 变化 1% 时，每个归一化输出点各变化多少」。
下面四个量都从 J 派生，用来判断「该动哪个参数、往哪个方向动、还剩多少空间」。

| 指标 | 符号 | 定义 | 含义 | 怎么读 |
|---|---|---|---|---|
| 列范数 | norm = ‖J_p‖ | 该列元素的平方和开方 | 这个参数整体响应有多强 | 越大越值得调；接近 0 说明基本无效，应冻结 |
| 投影 | proj = Jᵀr | 当前残差 r = 模型−数据，投到该列上的内积 | 残差在参数方向上有多大分量 | **正 = 该减小**，**负 = 该增大**；但只是局部线性近似，强非线性区可能反向，**仅供参考** |
| 可达范围 | reach | 到最近边界的距离 ÷ 当前值（双向取最大） | 参数还有多少活动空间 | 1.0 = 还有 ≥20%，足够；0.1 = 快撞边界，强调会失效 |
| 共线性 | cos(J_p, J_q) | 两列夹角的余弦 | 两个参数是不是在干同一件事 | >0.98 视为重复，同时调会互相抵消 |

读这些数时的三个要点：
1. **norm 只有大小没有方向**，单看它无法判断该增还是该减；
2. **proj 带符号**，但只是 ±5% 内的一阶近似，强非线性区可能给出反方向；
3. **reach 是双向最大值**，表示这个参数整体还剩多少活动空间。
"""

_KB_BOUNDS = None

def kb_bounds() -> dict:
    """从知识库 all.json 取全部 199 个参数的官方范围。

    单边界（0 ~ inf 这类）用默认值推算一个可用上界，避免步长用 inf 计算。
    """
    global _KB_BOUNDS
    if _KB_BOUNDS is not None:
        return _KB_BOUNDS
    path = (_MOD_DIR
            / "knowledge" / "params" / "all.json")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        _KB_BOUNDS = {}
        return _KB_BOUNDS
    # 单位 → 量级：只服务「默认值 0 且定义域无上限」的参数。
    # 这类参数自身没有量级可参照；早先一律猜 span=1.0，对电容（1e-12 F）
    # 错了 12 个数量级 —— 搜索第一步就跳到 0.01 F，再也回不来。
    ufile = (_MOD_DIR
             / "knowledge" / "params" / "unit_scale.json")
    try:
        unit_scale = {k: v for k, v in
                      json.loads(ufile.read_text(encoding="utf-8")).items()
                      if not str(k).startswith("_")}
    except Exception:
        unit_scale = {}

    out = {}
    for name, p in (data.get("params") or {}).items():
        lo, hi = p.get("lo"), p.get("hi")
        dflt = p.get("default")
        dflt = float(dflt) if isinstance(dflt, (int, float)) else 0.0
        us = unit_scale.get(p.get("unit") or "")
        if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
            out[name] = (float(lo), float(hi))
        elif isinstance(lo, (int, float)):
            # 无上限：有默认值的按「默认值 ×100」推（u0=0.17 → 17），
            # 只有默认值本身是 0 的才退回单位量级（cgso=0 → 0~1nF）。
            # 2026-11-06：默认值不一定是真实量级——igsdio/igddio 默认 1 A/m²，
            # 同单位量级是 1e10~1e19，实际要 ~3e11。按默认×100 推成 100 后，
            # plan 的 [1e8,1e14] 与定义域不相交 → bounds_for 回退定义域 → fit
            # 永远调不到栅结电流。单位上界比「默认×100」大 ≥3 个数量级时改用
            # 单位量级；rsc/rdc（100 vs 1）等仍保持原规则，避免范围无谓放宽。
            span = max(abs(dflt) * 100, 1.0)
            if us and (dflt == 0 or us[1] > span * 1000):
                out[name] = (float(lo), float(us[1]))
            else:
                out[name] = (float(lo), float(lo) + span)
        elif isinstance(hi, (int, float)):
            span = max(abs(dflt) * 100, 1.0)
            out[name] = (float(hi) - span, float(hi))
        elif us and dflt == 0:
            out[name] = (float(us[0]), float(us[1]))
        else:
            span = max(abs(dflt) * 10, 1.0)
            out[name] = (dflt - span, dflt + span)
    _KB_BOUNDS = out
    return out

_SEARCH_BOUNDS: dict = {}

def set_search_bounds(mapping: dict):
    """plan_node 调用：用 LLM 依据数据给出的搜索范围替换默认值。

    ⚠️ 必须原地 clear+update，不能重新绑定：拆分模块后 nodes_* 用
    `from agentic_pkg.core import *` 拿到的是导入时刻的对象引用；重新
    绑定会让它们的 _SEARCH_BOUNDS 永远指向旧空字典（2026-12-19 实测：
    plan 明明给了 30 条 param_bounds，nodes_setup 仍打印「未给」，
    nodes_fit 的 init 也拿不到 nominal）。
    """
    _SEARCH_BOUNDS.clear()
    _SEARCH_BOUNDS.update(
        {k: (float(v[0]), float(v[1]))
         for k, v in (mapping or {}).items()
         if isinstance(v, (list, tuple)) and len(v) == 2
         and all(isinstance(x, (int, float)) for x in v)
         and float(v[0]) < float(v[1])})

_SEARCH_NOMINAL: dict = {}

def set_search_nominal(mapping: dict):
    """plan_node 调用：记录 LLM 依数据估出的典型值（初值候选之一）。

    同 set_search_bounds：原地更新，保证星号导入方看到同一份数据。
    """
    _SEARCH_NOMINAL.clear()
    _SEARCH_NOMINAL.update({k: float(v) for k, v in (mapping or {}).items()
                            if isinstance(v, (int, float))})

def _extend_search_bounds(values: dict):
    """r41：把搜索范围扩展到包含实际采用的初值。

    LLM 给的 plan 范围可能不含数据反推值（exam_Q6：voff 反推 −2.93，
    plan 范围 [−2.4,−1.4]）→ 坐标步被夹到边界（大跳）→ 阈值护栏拒绝 →
    fit 无法推进。扩展时保留原窗口宽度，向越界方向补半个原宽度。
    """
    global _SEARCH_BOUNDS
    for k, v in (values or {}).items():
        if not isinstance(v, (int, float)):
            continue
        b = _SEARCH_BOUNDS.get(k)
        if not b:
            continue
        lo, hi = b
        span = max(hi - lo, abs(v) * 0.2, 1e-12)
        nlo, nhi = lo, hi
        if v < lo:
            nlo = v - span * 0.5
        if v > hi:
            nhi = v + span * 0.5
        if (nlo, nhi) != (lo, hi):
            _SEARCH_BOUNDS[k] = (nlo, nhi)
            print(f"         [bounds] {k}: [{lo:g}, {hi:g}] → "
                  f"[{nlo:g}, {nhi:g}]（含初值 {v:g}）")

def bounds_for(k: str):
    """搜索范围 = plan 给的数据驱动范围 ∩ 知识库定义域。

    - plan 没给该参数 → 退回定义域（模型允许的范围）
    - 两者都没有 → None（不裁剪）
    """
    dom = kb_bounds().get(k)
    srch = _SEARCH_BOUNDS.get(k)
    if dom and srch:
        lo, hi = max(dom[0], srch[0]), min(dom[1], srch[1])
        return (lo, hi) if lo < hi else dom
    return srch or dom

def _compact_facts(facts: dict) -> dict:
    """r152：facts 压缩为 prompt 版（去掉大数组，dimensions 只留范围/计数）。"""
    import copy
    f = copy.deepcopy(facts)
    f.pop("x_values", None)
    for g in f.get("groups") or []:
        for k in ("x_values", "y_values", "peaks"):
            g.pop(k, None)
    dims = f.get("dimensions") or {}
    compact = {}
    for k, v in dims.items():
        if isinstance(v, (list, tuple)) and len(v) > 6:
            try:
                nums = [float(x) for x in v]
                compact[k] = {"count": len(nums), "min": min(nums),
                              "max": max(nums), "head": nums[:6]}
            except (TypeError, ValueError):
                compact[k] = {"count": len(v), "head": list(v)[:6]}
        else:
            compact[k] = v
    if compact:
        f["dimensions"] = compact
    return f

def _clip(v: float, k: str) -> float:
    """夹候选值——只夹「定义域」，不夹 plan 的搜索窗口。

    搜索窗口是先验估计（LLM 依数据估的「值得搜哪里」），真值可能在其外。
    拿它当硬边界，搜索会贴边停下，decide 再把这个边界值当成「已收敛」——
    先验的错误就被固化成了结论。
    窗口只用于两件正当的事：起点（nominal）与步长量级（跨度），
    贴边且无改善时由 expand_window() 向外扩。
    """
    return _clip_domain(v, k)

def _clip_domain(v: float, k: str) -> float:
    """只夹到「定义域」（模型允许的取值范围），不考虑 plan 的搜索范围。

    J 是局部灵敏度，扰动点是「当前值 ± 小步」，与「值得搜索哪里」无关。
    用搜索范围去夹会把初值 + 步长夹到边界上（实测 cgso 初值 2.3e-12、
    plan 上限 1.2e-12，两侧都夹成 1.2e-12，扰动恒为同一点）。
    """
    r = kb_bounds().get(k)
    if not r:
        # r65：imin 系列模型要求 (0, inf]，0 会让 NanoSpice FATAL
        if str(k).startswith("imin") and v <= 0:
            return 1e-18
        return v
    lo, hi = r
    out = max(lo, min(hi, v))
    # r65：知识库 lo=0，但 imin/imin* 的 0 是非法值（实测 FATAL:
    # real parameter imin = 0）。这里加正下限，避免 J 扰动/搜索把 imin 设成 0。
    if str(k).startswith("imin") and out <= 0:
        out = 1e-18
    return out

def expand_window(k: str, factor: float = 2.0, include=None) -> tuple | None:
    """把 plan 的搜索窗口向外扩一档（仍受定义域约束）。

    以原窗口为中心放大 factor 倍；给了 include 时保证扩到包含该值
    （搜索从窗口外出发的情形）。已经顶到定义域、扩不动时返回 None。
    区间是先验，不是事实；贴边（或在窗外）且无改善，说明它可能估窄了。
    """
    global _SEARCH_BOUNDS
    srch = _SEARCH_BOUNDS.get(k)
    if not srch:
        return None
    lo, hi = srch
    span = hi - lo
    if span <= 0:
        return None
    mid = (lo + hi) / 2.0
    half = span * factor / 2.0
    nlo, nhi = mid - half, mid + half
    if include is not None:
        if include <= nlo:
            nlo = include - span * 0.5
        if include >= nhi:
            nhi = include + span * 0.5
    dom = kb_bounds().get(k)
    if dom:
        nlo, nhi = max(dom[0], nlo), min(dom[1], nhi)
    if (nlo, nhi) == (lo, hi) or nlo >= nhi:
        return None
    _SEARCH_BOUNDS[k] = (nlo, nhi)
    return (nlo, nhi)

_BASE_VIOLATIONS: set = set()

def set_base_violations(names):
    global _BASE_VIOLATIONS
    _BASE_VIOLATIONS = set(names or [])

async def evaluate_point(mcp: "McpClient", ctx, point: dict, tag: str,
                          profile: dict | None = None,
                          plan: dict | None = None,
                          domains=None) -> tuple[float, float | None, dict]:
    """设参数 → 测误差 → 导出曲线 → 打分。

    ⚠️ 误差口径：优先用**官方 RMS**（`rms_errors_by_page`，RMSE/max|y_data|，
    逐页平均），与 QA 报告的 RMS% 一致；曲线导出失败时回退到
    `get_view_group_error` 的 (RMS+MAX)/2（上界）。loss 的 err 项用前者。

    打分完全按 plan.objective：err_weight×err + Σ weight×|特征−目标|/目标。
    没有 objective 时就是纯误差。
    """
    # 只设置与模型当前值不同的参数（缓存见 McpClient._cur）：
    # 每个评估点原本要重设全部约 22 个参数（每次 2–3 s），是 fit 的主要耗时。
    # AGENTIC_GAN_DIFF_SET=0 可关闭该优化（调试/对比用）。
    _diff_on = os.environ.get("AGENTIC_GAN_DIFF_SET", "1") not in ("0", "false", "False")
    _cur = getattr(mcp, "_cur", None) if _diff_on else None
    _to_set = {}
    for k, v in point.items():
        if v is None:
            continue
        if _cur is not None and k in _cur:
            try:
                _old = float(_cur[k])
                _new = float(v)
                # 相对容差：不能用 max(1.0, …)——对 cgso/cgdo/cgdl 这类
                # 1e-13/1e-14 量级的参数，绝对 1e-12 会把所有扰动都当成
                # 「值未变」而跳过 set_param（CV 域整段搜索因此无响应）。
                if abs(_old - _new) <= 1e-12 * max(abs(_old), abs(_new), 1e-30):
                    continue
            except (TypeError, ValueError):
                if _cur.get(k) == v:
                    continue
        _to_set[k] = v
    for k, v in _to_set.items():
        await mcp.setp(ctx, k, v)
    # domains：域内评估只测本域页（提初模/单域搜索）；None = 全域
    err, _per = await mcp.view_pages(ctx, profile, domains=domains)

    # 搜索阶段统一用 get_view_group_error 的 err（(RMS+MAX)/2，免费）。
    # 官方口径 RMS 只在 check 的「候选阶段」（混合 err 接近收敛线时）计算，
    # 避免每个搜索点多一次 save_sim_result + vm_shape（约 2–4 s/源）。
    obj = (plan or {}).get("objective") or {}
    # r15：有 guardrails 时也要导曲线——候选要过 hard 护栏（B）。
    need_curves = bool(obj.get("terms")) or bool((plan or {}).get("guardrails"))
    shape, curves = {}, {}
    if need_curves:
        try:
            import subprocess
            proj = ctx["project"]
            # 本地后端（HSPICE）：模型曲线由后端仿真缓存直接提供，无需 ssh 导出
            _local = getattr(mcp, "local_curves", None)
            if callable(_local):
                curves.update(_local(ctx) or {})
            else:
                # r49：只导出**本域**数据源的曲线——域内评价若遍历全部源，
                # save_sim_result 会触发其他域（CV/S）的仿真，与「初模只仿本域」冲突。
                _all_srcs = [ctx.get("source") or "data"] + list(
                    (ctx.get("extra_paths") or {}).keys())
                _sd = ctx.get("source_domains") or {}
                sources = [s for s in _all_srcs
                           if not domains or _sd.get(s) in domains] or _all_srcs[:1]
                for src in sources:
                    remote_dir = f"/tmp/MeqlabProjects/{proj}/user/{tag}_{src}"
                    await mcp.call("save_sim_result", {
                        "data_source_name": src,
                        "model_source_name": ctx["model"], "path": remote_dir},
                        timeout=300)
                    r = subprocess.run([
                        "ssh", "-i", str(VM_SSH_KEY),
                        "-o", "StrictHostKeyChecking=no", VM_TARGET,
                        f"python3 /tmp/vm_shape.py {remote_dir}"],
                        capture_output=True, text=True, timeout=45)
                    for line in (r.stdout or "").splitlines():
                        if line.startswith("CURVES "):
                            try:
                                curves.update(json.loads(line[7:]))
                            except Exception:
                                pass
        except Exception as e:
            print(f"         (曲线导出跳过：{type(e).__name__})")

    # IV/CV 页误差用导出曲线在 Python 侧重算（与 MeQLab 同公式）：
    # - IV：跳过负电流段（模型 Igd 未标定，不能反向主导 IV 拟合）；
    # - CV：视图误差与导出曲线同源，重算只为与 IV 统一口径（r135 查明：
    #   曾误判「视图不重算（±10% 扰动 err 逐位相同）」，实为 agent 侧
    #   set_param 增量容差（绝对 1e-12）把 cgso/cgdo 量级扰动跳过，已改相对容差）。
    _calc_doms = set(domains) if domains else {"iv", "cv"}
    if curves and (_calc_doms & {"iv", "cv"}):
        _pyper = mixed_errors_by_page(curves, ctx.get("data_curves") or {},
                                      ctx.get("curve_pages"))
        _pyper = {p: v for p, v in _pyper.items()
                  if _domain_of_page(p) in _calc_doms}
        if _pyper:
            _per = {k: v for k, v in (_per or {}).items()
                    if _domain_of_page(k) not in _calc_doms}
            _per.update(_pyper)
            _pv = [float(v) for v in _per.values()
                   if isinstance(v, (int, float))]
            if _pv:
                err = sum(_pv) / len(_pv)

    # IG 页用对数误差（与 init/health 同口径）：线性误差被大电流点主导，
    # 亚阈/低电流段的相对偏差会被淹没。只对含 ig 的评估域（或全域）生效。
    if curves and (domains is None or "ig" in (domains or set())):
        _iglog = _ig_log_from_curves(curves, ctx.get("data_curves") or {})
        if _iglog is not None:
            _id_vals = [float(v) for p, v in (_per or {}).items()
                        if _domain_of_page(p) != "ig"
                        and isinstance(v, (int, float))]
            err = ((sum(_id_vals) + _iglog) / (len(_id_vals) + 1)
                   if _id_vals else _iglog)
    vals = eval_features(plan, curves) if need_curves else {}
    shape = {"features": vals} if vals else {}
    # r15（B）：候选的 hard 特征护栏检查。违反的候选在搜索层直接拒绝，
    # 即使它的聚合误差更低——这正是 cgdl=0 / vsat 超界这类“退化拟合”的出口。
    if (plan or {}).get("guardrails") and curves:
        try:
            _g = eval_guardrails(plan, model_curves=curves,
                                 data_curves=ctx.get("data_curves") or {})
            # r42：当前点本身已违反的硬护栏不参与候选拒绝——否则基线不可达时
            # 所有方向都被拒（exam_Q7：vth_cc_lin/ss_vds10/id_max_sat 同时违反，
            # voff±/nfactor± 全被拒，fit 原地踏步）。
            _bad = [x.get("name") for x in _g
                    if x.get("severity") == "hard"
                    and x.get("status") == "violated"
                    and x.get("name") not in _BASE_VIOLATIONS]
            if _bad:
                shape["guard_violations"] = _bad
        except Exception:
            pass
    # r165：亚阈对数项（仅当本轮调用的参数属于 plan 的亚阈特征参数集时才生效）。
    _log_sub = None
    if need_curves and curves:
        try:
            _lm = log_metrics_split(curves, ctx.get("data_curves") or {},
                                    vth=ctx.get("subthreshold_vth"))
            _sr = (_lm.get("summary") or {}).get("sub_valid_rms")
            if isinstance(_sr, (int, float)):
                _log_sub = float(_sr) / 100.0
        except Exception:
            pass
    if ctx.get("subth_mode"):
        _dn = int(ctx.get("_subth_diag_n") or 0)
        if _dn < 6:
            ctx["_subth_diag_n"] = _dn + 1
            print(f"         [subth-eval] need_curves={need_curves} "
                  f"curves={len(curves or {})} "
                  f"vth={ctx.get('subthreshold_vth')} log_sub={_log_sub}")
    # r178：亚阈攻关模式硬约束——不接受「亚阈改善、线性崩坏」的点。
    # 实测 stage0 接受 voff -2.615→-2.092，err 0.1346→0.3063（+127%）。
    # 2026-12-18：**默认关闭**（AGENTIC_GAN_SUBTH_GATE=1 可恢复）。原因：
    # 机制实验的完整大跳候选（1.0× 初值）在中途工作点必然先变差，
    # 「比基线差 10% 即 inf」把它提前判死——T1 实测 LLM 完整候选
    # （u0=0.02 组）被判 inf，只剩 0.5× 半程（u0 0.0074→0.0137），
    # ×7 量级的修正上不了场。保留软信息（err/shape 照常返回）。
    _subth_gate = os.environ.get("AGENTIC_GAN_SUBTH_GATE", "0") == "1"
    if _subth_gate and ctx.get("subth_mode") and err is not None:
        _be = ctx.get("_subth_base_err")
        _bp = ctx.get("_subth_base_params") or {}
        if _be is None:
            # r183：第一次评估「当前参数点」时设定基线；grid 候选不设基线。
            _same = bool(_bp) and all(
                (k not in point) or abs(float(point.get(k, 0)) - float(v))
                <= 1e-12 * max(1.0, abs(float(v)))
                for k, v in _bp.items() if isinstance(v, (int, float)))
            if _same:
                ctx["_subth_base_err"] = float(err)
        elif isinstance(_be, (int, float)) and _be > 0 and err > _be * 1.10:
            return float("inf"), err, shape
        _bv = _bp.get("voff")
        _pv = point.get("voff")
        if isinstance(_bv, (int, float)) and isinstance(_pv, (int, float)):
            _lim = max(0.2, 0.1 * abs(float(_bv)))
            if abs(float(_pv) - float(_bv)) > _lim:
                return float("inf"), err, shape
    if err is None:
        # 所有页 nan/缺失：该参数点不可评分。返回 inf 让上层（scan/fit）
        # 明确当作最差点跳过，而不是按 None 继续比较候选。
        return float("inf"), None, shape
    return eval_objective(plan, err, vals, log_sub=_log_sub,
                          point_params=set(point),
                          subth_mode=ctx.get("subth_mode")), err, shape

async def joint_grid_search(mcp: "McpClient", ctx, keys: list, tag: str,
                            profile: dict | None = None,
                            plan: dict | None = None,
                            frac: float | None = None,
                            domains=None) -> dict | None:
    """对 2–3 个参数做 3^k 小网格，目标是联合 loss（所有数据源的页）。

    为什么需要：模式搜索是坐标下降，单参数步会把「多域共享的参数」推向其中
    一域的局部最优。2026-11-03 IV-CV 实测：voff 在 IV 上最优 -2.70、在 CV 上
    最优 -2.60，坐标步按 IV 走就会牺牲 CV；先做联合小网格，让两域在同一目标
    下同时比较。

    返回与 evaluate_point 同构的 {loss, err, shape, params, grid}；参数不足
    或无有效点返回 None（调用方回退到普通搜索）。
    """
    max_params = int(cfg("search", "joint_max_params", default=2))
    points = max(3, int(cfg("search", "joint_points", default=3)))
    max_pts = int(cfg("search", "joint_max_points", default=9))
    keys = [k for k in keys if bounds_for(k)][:max_params]
    if len(keys) < 2:
        return None
    frac = (float(cfg("search", "joint_step_frac", default=0.10))
            if frac is None else float(frac))
    cur, axes = {}, {}
    for k in keys:
        v = await mcp.getp(ctx, k)
        if v is None:
            return None
        cur[k] = float(v)
        span, base = _step_base(cur[k], k)
        if points == 3:
            d = frac * base
            cand = sorted({_clip(cur[k] - d, k), cur[k], _clip(cur[k] + d, k)})
        else:  # 均匀 5 点（costly，仅在配置显式要求时）
            d = frac * base * 0.5
            vals = [cur[k] + d * (i - (points - 1) / 2) for i in range(points)]
            cand = sorted({_clip(v, k) for v in vals})
        if len(cand) < 2:
            return None
        axes[k] = cand
    import itertools
    pts = [dict(zip(axes, vals)) for vals in itertools.product(*axes.values())]
    if len(pts) > max_pts:
        print(f"         [grid] {len(pts)} 点超过上限 {max_pts}，只取前 {max_pts} 点")
        pts = pts[:max_pts]
    print(f"         [grid] 联合网格 {len(keys)} 参数 × {len(pts)} 点："
          f"{ {k: [f'{v:.3g}' for v in axes[k]] for k in keys} }")
    best = None
    for i, pt in enumerate(pts):
        sc, err, sh = await evaluate_point(mcp, ctx, pt, f"{tag}_g{i}", profile, plan,
                                           domains=domains)
        if best is None or sc < best[0]:
            best = (sc, err, sh, pt)
    for k, v in best[3].items():
        await mcp.setp(ctx, k, v)
    print(f"         [grid] 最优点 loss={best[0]:.4f} err={best[1]} → "
          f"{ {k: f'{v:.3g}' for k, v in best[3].items()} }")
    return {"loss": best[0], "err": best[1], "shape": best[2],
            "params": best[3], "grid": len(pts)}

def data_scales(pms_path: str) -> dict:
    """从数据文件算每个物理量（y 列名）的 RMS，作为向量归一化的固定尺度。

    尺度必须固定（来自数据，不随搜索参数变），否则 J 的差分会被归一化尺度的
    变化污染：无 intrinsic base 的参数（如 cgdo）从 0 扰动时，模型侧 RMS 从
    ~0 跳到 unit，归一化除以接近 0 的数，J 虚高 67 倍、把正常参数挤掉。
    返回 {y列名: rms}，多列组（Id-Vd）不参与（走「每列最大值」的形状比较）。
    """
    import math
    pages, hdr, rows = [], None, []
    try:
        for line in open(pms_path, encoding="utf-8", errors="ignore"):
            s = line.strip()
            if s.startswith("{group="):
                if hdr:
                    pages.append((hdr, rows))
                hdr, rows = s, []
            elif re.match(r"^[-\d.eE+]", s):
                q = s.split()
                if len(q) >= 2:
                    rows.append([float(x) for x in q])
        if hdr:
            pages.append((hdr, rows))
    except Exception:
        return {}

    scales = {}
    for h, r in pages:
        if not r or len(r[0]) <= 1:
            continue
        mv = re.search(r"p=([A-Za-z_]\w*)\(([^)]*)\)", h)
        ncol = len(r[0]) - 1
        if mv and ncol > 1:
            continue                      # 多列组走「每列最大值」，不在这里算
        m = re.search(r"\by=\(([^)]*)\)", h)
        ynames = [x.strip() for x in m.group(1).split(",")] if m else []
        yname = ynames[0] if ynames else None
        if not yname:
            continue
        vals = [row[1] for row in r if len(row) >= 2]
        if vals:
            rms = math.sqrt(sum(v * v for v in vals) / len(vals))
            scales[yname] = max(scales.get(yname, 0.0), rms)
    return scales

def load_data_vec(pms_path: str, meta: dict | None = None) -> list:
    """本地解析 pms → 归一化向量。

    给了 meta 时严格按 meta 的列/行标签对齐。MeQLab 导出 .dat 时会筛掉
    正偏置和无电流的列，不按标签对齐会让模型侧和数据侧的向量维度不一致
    （实测 408 vs 1170），投影和 J 就全跨空间了。
    """
    scales = data_scales(pms_path)

    def _yname(h):
        m = re.search(r"\by=\(([^)]*)\)", h or "")
        return m.group(1).split(",")[0].strip() if m else None

    def _norm(vals, yname):
        s = scales.get(yname) if yname else None
        if s and s > 0:
            return [v / s for v in vals]
        m = max((abs(v) for v in vals), default=0.0) or 1.0
        return [v / m for v in vals]

    pages = []
    hdr, rows = None, []
    for line in open(pms_path, encoding="utf-8", errors="ignore"):
        t = line.strip()
        if t.startswith("{group="):
            if hdr is not None:
                pages.append((hdr, rows))
            hdr, rows = t, []
        elif re.match(r"^[-\d.eE+]", t):
            q = t.split()
            if len(q) >= 2:
                rows.append([float(x) for x in q])
    if hdr is not None:
        pages.append((hdr, rows))

    if not meta:
        out = []
        for h, r in pages:
            if not r:
                continue
            if "id_vd" in h:
                for ci in range(len(r[0]) - 1):
                    col = [row[ci + 1] for row in r]
                    m = max((abs(v) for v in col), default=0.0) or 1.0
                    out.extend(v / m for v in col)
            else:
                col = [row[1] for row in r]
                out.extend(_norm(col, _yname(h)))
        return out

    out = []
    # ── id_vd：按 meta 的 Vgs 选列，按 meta 的 x 选行 ──
    spec = meta.get("id_vd")
    if spec:
        page = next(((h, r) for h, r in pages if "id_vd" in h and r), None)
        if page:
            h, r = page
            mv = re.search(r"p=Vgs\(([^)]*)\)", h)
            vgs = [float(x) for x in mv.group(1).split(",")] if mv else []
            want_x = {round(float(v), 6) for v in (spec.get("x") or [])}
            pick = [row for row in r if round(row[0], 6) in want_x] or r
            for vg in spec.get("vgs") or []:
                if not vgs or not pick:
                    continue
                ci = min(range(len(vgs)), key=lambda i: abs(vgs[i] - float(vg)))
                if ci + 1 >= len(pick[0]):
                    continue
                col = [row[ci + 1] for row in pick]
                m = max((abs(v) for v in col), default=0.0) or 1.0
                out.extend(v / m for v in col)

    # ── 单列组 single（vm_vec 的 meta["single"]，CV/Id_Vg/Pulse 都走这里）──
    # 按 y 列名 + vds 对齐数据侧的组，归一化用数据侧固定 RMS（与 vm_vec 同口径）。
    for item in meta.get("single") or []:
        yname = item.get("y")
        vds = item.get("vds")
        page = None
        for h, r in pages:
            if not r or _yname(h) != yname:
                continue
            mv = re.search(r"vds=(-?[\d.]+)", h)
            pv = float(mv.group(1)) if mv else None
            if vds is None:
                if pv is None:
                    page = r
                    break
            elif pv is not None and abs(pv - float(vds)) < 1e-6:
                page = r
                break
        if page is None:
            continue
        col = [row[1] for row in page]
        out.extend(_norm(col, yname))
    return out

def compute_projection(J: dict, model_vec: list, data_vec: list,
                       expected_len: int | None = None) -> dict:
    """proj[p] = Σ J[p][i] × r[i]，r = 模型 − 数据。

    长度不一致时抛错：zip 会静默截断，投影照常算出一个垃圾值。
    """
    if not model_vec or not data_vec:
        return {p: 0.0 for p in J}
    n_model, n_data = len(model_vec), len(data_vec)
    if n_model != n_data:
        raise ValueError(f"模型向量 {n_model} 维 ≠ 数据向量 {n_data} 维")
    if expected_len is not None and n_model != expected_len:
        raise ValueError(f"向量 {n_model} 维 ≠ 数据画像声明的 {expected_len} 维")
    for p, col in J.items():
        if col and len(col) != n_model:
            raise ValueError(f"J[{p}] 列长 {len(col)} ≠ 向量维度 {n_model}")
    r = [a - b for a, b in zip(model_vec, data_vec)]
    return {p: sum(j * ri for j, ri in zip(J[p], r)) for p in J if J[p]}

def _pick_source(ctx, domains=None) -> str:
    """按域选观测源（2026-11-05）。

    主源通常是 IV；额外源按 prepare 算好的 ctx["source_domains"] 归属。
    domains=None → 主源（历史行为）。找不到匹配源时回退主源并打印警告。
    """
    main = ctx.get("source") or "data"
    all_src = [main] + [s for s in (ctx.get("sources") or {}) if s != main]
    if not domains:
        return main
    sd = ctx.get("source_domains") or {}
    for s in all_src:
        if (sd.get(s) or "iv") in domains:
            return s
    print(f"         ⚠️ 域 {sorted(domains)} 无匹配数据源"
          f"（source_domains={sd}）→ 回退主源 {main}")
    return main

def _obs_domains(stage_name: str, params=None) -> set:
    """当前阶段的观测域集合（支持 "iv+cv:params" 的跨域阶段）。"""
    m = re.match(r"^([a-z+]+):", str(stage_name or "").lower())
    if m:
        ds = {d for d in m.group(1).split("+")
              if d in ("iv", "ig", "cv", "s", "pulse")}
        if ds:
            return ds
    return {_domain_of_stage(stage_name, params)}

def _jac_cache_key(ctx, state, name: str, params: list, domains) -> str:
    """J 缓存键：阶段/域/开关/参数中心值/源集合/尺度 任一变化即失效。"""
    import hashlib
    srcs = _pick_sources(ctx, domains)
    sp = state.get("params") or {}
    vals = [(k, round(float(sp.get(k)), 12)) for k in params
            if isinstance(sp.get(k), (int, float))]
    parts = [str(name), ",".join(sorted(domains)),
             switches_fingerprint(state.get("switches")),
             repr(sorted(vals)), ",".join(srcs),
             ",".join(str((ctx.get("sources", {}).get(s) or {}).get("data_path"))
                      for s in srcs)]
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:12]

def _spar_data_vec(path: str) -> list:
    """数据侧 spar pms → 与模型 S 向量同序的 8 列/频点向量。"""
    import re as _re
    pages, cur = {}, None
    try:
        txt = open(path, encoding="utf-8", errors="ignore").read()
    except OSError:
        return []
    for line in txt.splitlines():
        s = line.strip()
        if not s or s.startswith(("//", "#", "!")):
            continue
        if s.startswith("{group="):
            m = _re.search(r"condition=\(([^)]*)\)", s)
            cur = pages.setdefault(_sp_norm_cond(m.group(1) if m else "default"), [])
            continue
        if cur is None:
            continue
        parts = _re.split(r"[\s,]+", s)
        if len(parts) >= 9:
            try:
                cur.append([float(x) for x in parts[:9]])
            except ValueError:
                pass
    out = []
    for cond in sorted(pages):
        for rec in sorted(pages[cond], key=lambda x: x[0]):
            out.extend(rec[1:9])
    return out

def _data_vec_for_domains(ctx, domains, jac_meta) -> list | None:
    """按 export_vec 的 segments 顺序拼接数据向量（不再固定主源）。"""
    segs = (jac_meta or {}).get("segments") or []
    if not segs:
        return None
    out = []
    for seg in segs:
        src = seg.get("source")
        path = (ctx.get("sources", {}).get(src) or {}).get("data_path") or ""
        if seg.get("kind") == "s":
            dv = _spar_data_vec(path)
        else:
            dv = load_data_vec(path, seg.get("meta")) if path else []
        n = seg.get("n") or 0
        if not dv or (n and len(dv) != n):
            print(f"         ⚠️ 投影数据段 {src} 长度 "
                  f"{len(dv) if dv else 0} ≠ 模型 {n} → 跳过投影")
            return None
        out.extend(dv)
    return out

def _pick_sources(ctx, domains=None) -> list:
    """按域选观测源列表（J 多源拼接用）。

    返回 ctx.sources 顺序下所有匹配域的源：CV 需要 cgs+cgd+cds 一起观测
    （CGDO 只在 Cgd 上可见），IV 需要 id_vd+id_vg（亚阈参数在 Id-Vg 上
    才明显）。只取第一个源会让「只影响另一个源的参数」差分恒为零。
    """
    main = ctx.get("source") or "data"
    all_src = [main] + [s for s in (ctx.get("sources") or {}) if s != main]
    if not domains:
        return [main]
    sd = ctx.get("source_domains") or {}
    out = [s for s in all_src if (sd.get(s) or "iv") in domains]
    return out or [main]

async def _local_export_vec(mcp, ctx, domains) -> tuple[list, dict]:
    """本地后端：view_pages 后用缓存曲线构造归一化观测向量。

    归一化尺度用数据侧 max|y|（固定，不随参数变），保证同一参数点的
    lo/hi 两个向量可比；曲线按键排序，向量维度稳定。
    """
    try:
        await mcp.view_pages(ctx, ctx.get("_jac_profile"), domains=domains)
    except Exception:
        pass
    mc = dict(mcp.local_curves(ctx) or {})
    dcur = (ctx or {}).get("data_curves") or {}
    pages = (ctx or {}).get("curve_pages") or {}
    vec = []
    for key in sorted(mc, key=str):
        page = pages.get(key) or _page_of_curve(key)
        if domains and _domain_of_page(page) not in set(domains):
            continue
        dpts = dcur.get(key) or []
        if not dpts:
            continue
        mx = max(abs(float(y)) for _, y in dpts) or 1.0
        vec.extend(float(y) / mx for _, y in sorted(mc[key]))
    meta = {"sources": ["local"],
            "segments": [{"source": "local", "kind": "vec",
                          "n": len(vec), "meta": {}}]}
    return vec, meta


async def export_vec(mcp: "McpClient", ctx, tag: str,
                     domains=None) -> tuple[list, dict]:
    """导出 .dat → (归一化向量, meta)。

    domains: 观测域（如 {"cv"}）。同域的所有数据源都会导出并**拼接**成一条
    观测向量（CV: cgs+cgd+cds；IV: id_vd+id_vg）。只取第一个源会让「只影响
    另一个源的参数」差分恒为零——实测 cgdo 在 Cgs 上完全无响应。
    """
    _local = getattr(mcp, "local_curves", None)
    if callable(_local):
        return await _local_export_vec(mcp, ctx, domains)
    import pathlib
    import subprocess
    import tempfile
    srcs = _pick_sources(ctx, domains)
    _prof = ctx.get("_jac_profile")
    scales = ctx.get("data_scales") or {}
    scales_by_src = ctx.get("data_scales_by_source") or {}
    vec_all, meta_all = [], {"sources": [], "segments": []}
    for _i, src in enumerate(srcs):
        # r38：save_sim_result 只导出「当前视图」的仿真结果；参数 setp 后视图
        # 不会自动重算（新 MeQLab 实测），直接导出会拿到上一次视图的旧值
        # → J 恒零（exam_Q2：voff/nfactor 的 ‖J‖=0）。导出前按该源的页重建。
        if _prof:
            try:
                pages = [p for p in (_prof.get("pages") or [])
                         if (p.get("source") or (ctx.get("source") or "data"))
                         == src]
                await mcp.view_pages(
                    ctx, {**_prof, "pages": pages} if pages else _prof,
                    domains=domains)
            except Exception as e:
                print(f"         (export_vec 视图刷新失败 {src}："
                      f"{type(e).__name__}: {e})")
        remote = f"/tmp/MeqlabProjects/{ctx['project']}/user/{tag}_{_i}"
        await mcp.call("save_sim_result", {
            "data_source_name": src,
            "model_source_name": ctx["model"], "path": remote}, timeout=300)
        # S 源：vm_vec.py 只解析 Id 曲线格式，这里直接解析 spar .dat 的
        # 复数向量（s11/s12/s21/s22 实部+虚部，S 参数本身 0~1 量级）。
        if (ctx.get("source_domains") or {}).get(src) == "s":
            r = subprocess.run([
                "ssh", "-i", str(VM_SSH_KEY),
                "-o", "StrictHostKeyChecking=no", VM_TARGET,
                f"cat {remote}/*.dat 2>/dev/null"],
                capture_output=True, text=True, timeout=60)
            _pages = _spar_pages_text(r.stdout or "")
            vec = []
            for _cond in sorted(_pages):
                for rec in sorted(_pages[_cond], key=lambda x: x[0]):
                    _f, s11, s12, s21, s22 = rec
                    vec.extend([s11.real, s11.imag, s12.real, s12.imag,
                                s21.real, s21.imag, s22.real, s22.imag])
            if vec:
                vec_all.extend(vec)
                meta_all["sources"].append(src)
                meta_all["segments"].append(
                    {"source": src, "kind": "s", "n": len(vec), "meta": {}})
            else:
                print(f"         (export_vec {src}：S 向量为空 → 跳过)")
            continue
        # 归一化尺度：数据侧固定 RMS，lo/hi 共用同一份 —— 否则无 base 的参数
        # （cgdo）从 0 扰动时模型侧 RMS 接近 0，J 被放大。尺度由 audit 算好。
        scales_arg = ""
        _sc = scales_by_src.get(src) or scales
        if _sc:
            local_scales = (pathlib.Path(tempfile.gettempdir())
                            / f"scales_{tag}_{_i}.json")
            local_scales.write_text(json.dumps(_sc), encoding="utf-8")
            remote_scales = f"{remote}.scales.json"
            subprocess.run(
                ["scp", "-i", str(VM_SSH_KEY), "-o", "StrictHostKeyChecking=no",
                 str(local_scales), f"{VM_TARGET}:{remote_scales}"],
                capture_output=True, timeout=30)
            try:
                local_scales.unlink()
            except OSError:
                pass
            scales_arg = f" --scales {remote_scales}"
        r = subprocess.run([
            "ssh", "-i", str(VM_SSH_KEY),
            "-o", "StrictHostKeyChecking=no", VM_TARGET,
            f"python3 /tmp/vm_vec.py {remote}{scales_arg}"],
            capture_output=True, text=True, timeout=60)
        _meta, vec = {}, []
        for line in (r.stdout or "").splitlines():
            if line.startswith("META "):
                try:
                    _meta = json.loads(line[5:])
                except Exception:
                    _meta = {}
            elif line.strip():
                try:
                    vec = [float(x) for x in line.split()]
                except ValueError:
                    pass
        if vec:
            vec_all.extend(vec)
            meta_all["sources"].append(src)
            meta_all["segments"].append(
                {"source": src, "kind": "vec", "n": len(vec), "meta": _meta})
        else:
            print(f"         (export_vec {src}：空向量 → 跳过)")
    return vec_all, meta_all

async def compute_group_jacobian(mcp: "McpClient", ctx, params: list,
                                 domains=None) -> tuple:
    """全量 J：每个参数扰动一次，导出归一化输出，中心差分。

    domains: 当前阶段的域（如 {"cv"}）。观测向量从对应域的数据源导出；
    不给则用主源（IV）。CV 参数只在 CV 曲线上可观测，用 IV 向量会得到全零 J。


    扰动口径：非零参数 ±1%（相对当前值）；严格 0 值参数没有相对尺度，
    改用「零值尺度/范围跨度的 ±1%」作绝对步长 —— 否则该参数 J 恒零。

    成本：每次采样约 3.5 秒（1.5s 仿真 + 2s 解析）；
    3 参数 = 7 次 ≈ 25 秒。
    """
    tag_base = f"jac_{int(time.time())}"
    J = {}
    cur = {}
    meta = {}
    for p in params:
        v0 = await mcp.getp(ctx, p)
        cur[p] = v0
        if v0 is None:
            print(f"         [J] {p}: get_param 读不到值 → 跳过")
            J[p] = None
            continue

        # 扰动口径：非零参数一律用相对 1% 步长（1e-14 量级的 cgdo 也一样）；
        # 只有严格 0 值参数没有相对尺度，才改用「零值尺度/范围跨度」的绝对步长。
        # 旧的 `unit < 1e-12` 阈值会把 cgdo(7.8e-14) 的步长放大到 1e-11
        # （约 128 倍），J 跑出线性区（‖J‖ 19.8 失真），CV 阶段把平台值调歪。
        if abs(v0) > 0:
            unit = abs(v0) * 0.01
            lo_v, hi_v = v0 * 0.95, v0 * 1.05
        else:
            bb = bounds_for(p)
            zs = _zero_scale(p)
            if isinstance(zs, (int, float)) and zs > 0:
                # 0 值参数：用数据反推/plan/默认量级，不用知识库跨度（1e-9）
                unit = zs
            elif not bb or bb[1] <= bb[0]:
                print(f"         [J] {p}: 无可用范围 bounds={bb} → 跳过")
                J[p] = None
                continue
            else:
                unit = (bb[1] - bb[0]) * 0.01     # 1% 的单位（绝对）
            lo_v, hi_v = _clip_domain(v0 - unit, p), _clip_domain(v0 + unit, p)
            # v0 在范围外时（如 rdc 默认 0 但下限 1e-4），两侧都会被夹到同一边
            if lo_v > hi_v:
                lo_v, hi_v = hi_v, lo_v
        if hi_v == lo_v:
            print(f"         [J] {p}: 扰动被夹成同一点 lo={lo_v} hi={hi_v} → 跳过")
            J[p] = None
            continue

        # ── 自适应步长 ────────────────────────────────────────
        # 步长是「范围的 1%」，范围若偏离数据量级（例如 0 值参数退到知识库的
        # 通用上限 1e-9，而实测电容是 1e-12），步长会大 800 倍，仿真畸变、
        # 导出直接失败。反过来步长太小时差分恒为 0，J 也拿不到。
        # 这里按 J 的结果自己判断：导出失败 → 缩小 10 倍；全零 → 放大 10 倍。
        # 最多 3 次，仍不行才放弃。
        J[p] = None
        for attempt in range(3):
            vecs = []
            for i, v in enumerate((lo_v, hi_v)):
                await mcp.setp(ctx, p, v)
                vv, m = await export_vec(mcp, ctx, f"{tag_base}_{p}_{i}_a{attempt}",
                                         domains=domains)
                vecs.append(vv)
                if not meta:
                    meta = m
            await mcp.setp(ctx, p, v0)

            if not vecs[0] or len(vecs[0]) != len(vecs[1]):
                shrink = True
                why = f"导出失败(len {len(vecs[0])}/{len(vecs[1])})"
            else:
                denom = (hi_v - lo_v) / unit
                jv = [(a - b) / denom for a, b in zip(vecs[1], vecs[0])]
                if any(abs(x) > 1e-12 for x in jv):
                    J[p] = jv
                    print(f"         [J] {p}: v0={v0:.4g} 步长={unit:.3g} "
                          f"扰动=[{lo_v:.4g},{hi_v:.4g}] {len(jv)}维"
                          f"（第 {attempt + 1} 次成功）")
                    break
                shrink = False
                why = "差分全零"

            new_unit = unit / 10 if shrink else unit * 10
            lo2, hi2 = _clip_domain(v0 - new_unit, p), _clip_domain(v0 + new_unit, p)
            if lo2 > hi2:
                lo2, hi2 = hi2, lo2
            if hi2 == lo2:
                print(f"         [J] {p}: 调步长后两侧重合（{why}）→ 放弃")
                break
            print(f"         [J] {p}: {why} → 步长 {unit:.3g} → {new_unit:.3g}")
            unit, lo_v, hi_v = new_unit, lo2, hi2
        else:
            print(f"         [J] {p}: 3 次尝试仍未得到有效差分 → 放弃")
    print(f"         [J] 汇总: " + ", ".join(
        f"{k}={'None' if v is None else f'{len(v)}维'}" for k, v in J.items()))
    return J, cur, meta

def _norm(v) -> float:
    return math.sqrt(sum(x * x for x in v))

def switches_fingerprint(switches: dict | None) -> str:
    """开关集合的短指纹，用于让「依赖开关的缓存」失效。

    J / 投影 / 曲线都在当前开关下测得；开关一变这些全部作废。
    用短哈希而不是完整 JSON，避免 state 里塞长字符串。
    """
    import hashlib
    items = sorted((str(k), v) for k, v in (switches or {}).items()
                   if v is not None)
    return hashlib.sha1(repr(items).encode()).hexdigest()[:8]

def param_reach(p: str, value, proj=None) -> float:
    """沿「改进方向」的相对可达范围（相对当前值的比例，1.0 = 100%）。

    proj = Jᵀr：正 → 该减小 → 只能用向下的空间；负 → 该增大 → 用向上的空间。
    无方向信息时取双向最大值。select_independent 与 decide 共用此口径。

    口径用「定义域」而不是 plan 的搜索窗口：窗口只是先验的搜索建议，
    不是参数真的走不到的地方（_clip 也不再按它裁剪）。
    """
    if value in (None, 0):
        return 1.0
    r = kb_bounds().get(p) or bounds_for(p)
    if not r:
        return 1.0
    lo, hi = r
    up = (hi - value) / abs(value)
    dn = (value - lo) / abs(value)
    if proj is None or proj == 0:
        return max(up, dn)
    return dn if proj > 0 else up

def select_independent(J: dict, params: list, current: dict | None = None,
                       proj: dict | None = None,
                       max_k: int | None = None, corr_thr: float | None = None,
                       stop_ratio: float | None = None,
                       feature_dev: dict | None = None) -> list:
    """按 utility 降序选参数：绝对无响应的冻结，相对太弱的停止本阶段搜索。

    utility = ‖J‖ × min(1, reach/0.2) × dev_factor
      · dev_factor = 1 + 0.5·log10(1+dev)，dev 是该参数映射特征的最大相对偏离。
      · 2026-11-01：只按 J 排序会把「J 大但特征已达标」的参数优先，也会把
        「J≈0 但特征严重偏离」的参数漏掉（工作点漂移，局部线性化失效）。
        联合特征偏离后，两个方向都能被看到。
    选择规则（按降序扫描）：
      · ‖J‖ < 2e-5 且 dev < 0.3 → 绝对无响应，跳过（dev 大的仍保留）
      · utility < stop_ratio × 最大值 → 后面的更弱，直接停止
      · 与已选列共线          → 跳过
      · 达到 max_params       → 硬上限兜底
    """
    max_k = int(cfg("select", "max_params", default=5)) if max_k is None else max_k
    corr_thr = float(cfg("select", "corr_thr", default=0.98)) if corr_thr is None else corr_thr
    stop_ratio = float(cfg("select", "stop_ratio", default=0.05)) if stop_ratio is None else stop_ratio
    J = {p: v for p, v in (J or {}).items() if v}
    if not J:
        return params[:max_k]

    nrm = _norm

    def cos(a, b):
        na, nb = nrm(a), nrm(b)
        return sum(x * y for x, y in zip(a, b)) / (na * nb) if na * nb > 0 else 0.0

    def reach(p) -> float:
        """相对可达范围（沿 Jᵀr 指示的方向，与 decide 节点同口径）。"""
        if not current or p not in current:
            return 1.0
        return param_reach(p, current[p], (proj or {}).get(p))

    _dev = feature_dev or {}

    def utility(p) -> float:
        # 范数 × min(1, reach/0.2)：20% 可达范围视为「空间充分」；
        # 再乘特征偏离因子：偏离越大，该参数越值得进候选（上限 3 倍，防止
        # 一个 40 倍的偏离把其余参数全压掉）。
        base = nrm(J[p]) * min(1.0, reach(p) / 0.2)
        d = max(0.0, float(_dev.get(p) or 0.0))
        dev_factor = 1.0 + 0.5 * math.log10(1.0 + min(d, 100.0))
        return base * min(dev_factor, 3.0)

    ranked = sorted(J, key=lambda p: -utility(p))
    max_u = utility(ranked[0]) if ranked else 0.0
    for p in ranked:
        print(f"         [J] {p}: ‖J‖={nrm(J[p]):.4f} reach={reach(p)*100:.1f}% util={utility(p):.4f}")
    selected = []
    skipped = {}          # 参数 → 未入选原因
    for p in ranked:
        v = J[p]
        nv = nrm(v)
        u = utility(p)
        ratio = (u / max_u) if max_u else 0.0
        # J≈0 但特征偏离大：可能是工作点漂移/参数饱和，不能直接判无效
        if nv < 2e-5 and float(_dev.get(p) or 0.0) < 0.3:
            skipped[p] = "绝对无响应"
            continue
        # 降序扫描：一旦低于相对阈值，后面的只会更弱，直接停
        if max_u > 0 and u < stop_ratio * max_u:
            skipped[p] = f"utility {ratio:.1%} < 阈值 {stop_ratio:.0%}"
            for rest in ranked[ranked.index(p) + 1:]:
                skipped.setdefault(rest, "更弱，未评估")
            break
        if any(abs(cos(v, J[q])) > corr_thr for q in selected):
            skipped[p] = "与已选列共线"
            continue
        selected.append(p)
        if len(selected) >= max_k:
            for rest in ranked[ranked.index(p) + 1:]:
                skipped.setdefault(rest, f"超出硬上限 {max_k}")
            break

    if not selected:
        selected = ranked[:1]

    # 显式列出结果：入选 / 未入选及原因
    print(f"         入选 {len(selected)} 个：" +
          "、".join(f"{p}(util {utility(p)/max_u:.0%})" if max_u else p for p in selected))
    for p, why in skipped.items():
        if why:
            print(f"         未入选 {p}：{why}")
    return selected

_DATA_PATH_GLOBAL = ""

_CURVES_CACHE = None

_ZERO_SCALE_CACHE: dict = {}

def _data_curves_cached():
    global _CURVES_CACHE
    if _CURVES_CACHE is None and _DATA_PATH_GLOBAL:
        try:
            _CURVES_CACHE = load_curves(_DATA_PATH_GLOBAL)
        except Exception:
            _CURVES_CACHE = {}
    return _CURVES_CACHE or {}

def _vds_of(k):
    m = re.search(r"vds=([\d.]+)", str(k))
    return float(m.group(1)) if m else None

def _curve_end(prefix: str, curves: dict | None = None, low: bool = True):
    """取某类曲线（最高 Vds 页）的低端/高端 20% 中位数。"""
    cv = curves if curves is not None else _data_curves_cached()
    ks = [k for k in cv if str(k).split("@")[0] == prefix]
    if not ks:
        return None
    ks.sort(key=lambda x: (_vds_of(x) if _vds_of(x) is not None else -1))
    pts = sorted(cv[ks[-1]], key=lambda p: p[0])
    if len(pts) < 3:
        return None
    n = max(1, len(pts) // 5)
    seg = pts[:n] if low else pts[-n:]
    ys = sorted(abs(y) for _, y in seg if y != 0)
    return ys[len(ys) // 2] if ys else None

def _curve_peak(prefix: str, vds: float, curves: dict | None = None):
    cv = curves if curves is not None else _data_curves_cached()
    ks = [k for k in cv if str(k).split("@")[0] == prefix and _vds_of(k) == vds]
    vals = []
    for k in ks:
        ys = [abs(y) for _, y in cv[k] if y != 0]
        if ys:
            vals.append(max(ys))
    return sorted(vals)[len(vals) // 2] if vals else None

def _cv_vdsat_fit(curves: dict | None) -> dict | None:
    """从 Cgd 峰值随 Vds 的衰减，联合反推 (vdsatcv, cgdo, cgdl)。

    模型（ASM-HEMT CV 部分）：
        Cgd(Vds) = cgdo − cgdl · VdseffCV
        VdseffCV = Vds · s / sqrt(Vds² + s²),  s = vdsatcv

    数据侧用每页 **低 Vgd 端**（强关断，最接近纯交叠电容）的
    20% 点中位数作代表值。网格扫 s，对每个 s 用线性最小二乘解
    (cgdo, cgdl)，取残差最小者。

    为什么不用峰值：峰值在导通端，混入本征电荷项，实测拟合出
    s=53 V（>最大 Vds=40，不可辨识）；用低端 s=26 V、残差也更小。
    为什么不用 activation_inits 的范围中点：中点只是让参数「可动」，
    不是饱和膝点的估计。
    """
    pts = []
    for k, v in (curves or {}).items():
        if not str(k).startswith("Cgd@") or not v:
            continue
        vds = _vds_of(k)
        if vds is None:
            continue
        p = sorted(v)
        k_low = max(1, len(p) // 5)
        ys_low = sorted(y for _, y in p[:k_low])
        val = ys_low[len(ys_low) // 2]
        if val > 0:
            pts.append((float(vds), float(val)))
    if len(pts) < 3:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    best = None
    for i in range(400):
        s = 0.5 * (200.0 / 0.5) ** (i / 399.0)
        ve = [x * s / math.sqrt(x * x + s * s) for x in xs]
        mv = sum(ve) / n
        varv = sum((v - mv) ** 2 for v in ve)
        if varv <= 0:
            continue
        cov = sum((v - mv) * (y - my) for v, y in zip(ve, ys))
        cgdl = -cov / varv          # 斜率 = −cgdl
        if cgdl < 0:
            continue
        cgdo = my + cgdl * mv
        res = sum((cgdo - cgdl * v - y) ** 2 for v, y in zip(ve, ys))
        if best is None or res < best[0]:
            best = (res, s, cgdo, cgdl)
    if best is None:
        return None
    res, s, cgdo, cgdl = best
    return {"vdsatcv": s, "cgdo": cgdo, "cgdl": cgdl,
            "rms": math.sqrt(res / n), "n": n,
            "ratio": ys[0] / ys[-1] if ys[-1] else None}

def _zero_scale(k: str, curves: dict | None = None):
    """0 值参数的量级（用于初值/扰动/步长）。

    优先级：数据反推 > plan 典型值 > 知识库默认 > 窗口 1%。
    数据反推：
      cgso ← Cgs 高 Vds 页低端
      cgdo ← Cgd 高 Vds 页低端
      cgdl ← (Cgd@低Vds − Cgd@高Vds)/Vdseff(高Vds)
      cdso ← Cds 低端
    """
    if k in _ZERO_SCALE_CACHE:
        return _ZERO_SCALE_CACHE[k]
    cv = curves if curves is not None else _data_curves_cached()
    v = None
    try:
        if k == "cgso":
            v = _curve_end("Cgs", cv, low=True)
        elif k == "cgdo":
            v = _curve_end("Cgd", cv, low=True)
        elif k == "cgdl":
            vs = sorted({_vds_of(x) for x in cv
                         if str(x).startswith("Cgd@") and _vds_of(x) is not None})
            if len(vs) >= 2:
                c_lo = _curve_peak("Cgd", vs[0], cv)
                c_hi = _curve_peak("Cgd", vs[-1], cv)
                if c_lo and c_hi and c_lo > c_hi:
                    s = 25.0
                    vhi = vs[-1]
                    vdseff = vhi * s / math.sqrt(vhi * vhi + s * s)
                    v = (c_lo - c_hi) / max(vdseff, 1e-9)
        elif k == "cdso":
            v = _curve_end("Cds", cv, low=True)
    except Exception:
        v = None
    # 电容类参数只能由数据反推；没有对应曲线就返回 None，
    # 不能回退到知识库跨度（cdso 无 Cds 页 → 1e-11 会污染拟合）
    if k in ("cgso", "cgdo", "cgdl", "cdso"):
        _ZERO_SCALE_CACHE[k] = (v if (isinstance(v, (int, float)) and v > 0)
                                else None)
        return _ZERO_SCALE_CACHE[k]
    if not (isinstance(v, (int, float)) and v > 0):
        nom = _SEARCH_NOMINAL.get(k)
        if isinstance(nom, (int, float)) and nom:
            v = float(nom)
    if not (isinstance(v, (int, float)) and v > 0):
        d = (kb_params().get(k) or {}).get("default")
        if isinstance(d, (int, float)) and d:
            v = float(d)
    if not (isinstance(v, (int, float)) and v > 0):
        b = bounds_for(k)
        if b and b[1] > b[0]:
            v = (b[1] - b[0]) * 0.01
    _ZERO_SCALE_CACHE[k] = v
    return v

_PARAM_CACHES = ("coupling_scan", "groups_merged", "jacobian_cache",
                 "refine_done", "domain_baseline")

_INVALIDATE_MAP = {
    "switch_change": _PARAM_CACHES,      # 开关变了，所有参数响应都变
    "reinit": _PARAM_CACHES,             # 初值整组更换
    "rollback": ("coupling_scan", "groups_merged", "refine_done"),
    "magnitude_jump": ("jacobian_cache",),
    "custom_stage": (),                  # 只改阶段组织，参数与缓存仍有效
}

_CACHE_EMPTY = {"coupling_scan": {}, "groups_merged": False,
                "jacobian_cache": {}, "refine_done": False,
                "domain_baseline": {}}

def invalidate(state: dict, reason: str) -> dict:
    """按失效原因返回需要写回 state 的清空字段（打印便于复盘因果）。"""
    keys = _INVALIDATE_MAP.get(reason, ())
    upd = {}
    for k in keys:
        v = _CACHE_EMPTY[k]
        upd[k] = dict(v) if isinstance(v, dict) else v
    if upd:
        print(f"[cache] 因 {reason} 清空：{sorted(upd)}")
    return upd

def _probe_domains(state, cur_dom: str | None, st: int = 0):
    """机制试验/配套参数探测的评估域（r81）。

    两种探针：
      - 域内：初模/域内 stage 只测当前域（ABCD 的 A/B 只按本域误差；
        CV/S 参数未调时，它们的误差不能判断当前探测方向，还白耗仿真）；
      - 全域：联调/refine/跨域回检/阶段表走完时测全部源（看跨域恶化）。
    配置：`search.probe_domains` = auto|current|global；
    环境变量 `AGENTIC_GAN_PROBE_DOMAINS` 优先（调试用）。
    返回 set（域内）或 None（全域）。
    """
    mode = (os.environ.get("AGENTIC_GAN_PROBE_DOMAINS")
            or str(cfg("search", "probe_domains", default="auto") or "auto")
            ).strip().lower()
    if mode == "current":
        return {cur_dom} if cur_dom else None
    if mode == "global":
        return None
    # auto：非域内阶段一律全域
    if cur_dom not in ("iv", "ig", "cv", "s", "pulse"):
        return None
    try:
        stages = effective_stages(state)
        if st >= len(stages):                       # L3 / refine
            return None
    except Exception:
        pass
    if str(state.get("layer") or "").upper() == "L3":
        return None
    # r173：初模（IV/CV/IG/Pulse）不再因 domain_feedback 触发全域 probe。
    # 旧逻辑把「旧域被牵动」当作需要全源评价，结果初模每个候选都去测 S 源
    # （S 仿真极慢，且 S 参数未调时误差不能判断探测方向）。
    # 全域 probe 只留给 S 阶段/refine/联调（探针的原始用途）。
    if cur_dom == "s" or state.get("refine_done"):
        return None
    return {cur_dom}

async def probe_candidates(mcp: "McpClient", ctx, base: dict, moves: dict,
                           directions: int = 4, scales=(0.1, 0.5),
                           targets: dict | None = None,
                           domains=None, profile=None, plan=None) -> dict | None:
    """多方向 × 多尺度探测一组参数增量，返回最优候选（2026-11-05）。

    与 scan_coupling_groups 的循环同构，抽出来供「配套参数应用前」复用：
    单点应用可能刚好落在坏区（实测：cgdl=1e-13 把误差从 0.25 拉到 0.78），
    先用 4 方向 × 2 尺度（8 次）探测，选最优方向/尺度再进 fit。

    base:  当前参数 {p: v}（必须是模型实测值）
    moves: {p: 基准步长}（该参数“1 倍”增量，按参数量级给）
    targets: LLM 给的完整初值 {p: v}。探测网格最大只到 0.5 倍移动，
        完整初值（1.0 倍）必须作为额外候选一起评估——否则 LLM 的大跳
        从未上场，局部半程最优会被误当成整段最优（LLM 给的大跳目标
        可能被局部网格完全绕过）。
    返回 {"params", "loss", "err", "direction", "scale"} 或 None（全部失败）。
    """
    keys = [k for k in moves if k in base and bounds_for(k)]
    if not keys:
        return None
    d0 = [1] * len(keys)
    dirs = [d0, [-x for x in d0]]
    if len(d0) >= 2 and directions >= 4:
        f1 = list(d0); f1[0] = -f1[0]; dirs.append(f1)
        fa = [-x for x in d0]; fa[0] = -fa[0]; dirs.append(fa)
    seen = []
    for d in dirs:
        if d not in seen:
            seen.append(d)
    dirs = seen[:max(2, directions)]
    best, n = None, 0
    # 基线（不动的当前点）
    sc0, err0, _ = await evaluate_point(
        mcp, ctx, dict(base), f"probe_base_{int(time.time())}",
        profile, plan, domains=domains)
    for frac in scales:
        for d in dirs:
            q = dict(base)
            for k, sgn in zip(keys, d):
                q[k] = _clip(base[k] + sgn * frac * moves[k], k)
            if all(abs(q[k] - base[k]) <= 0 for k in keys):
                continue
            n += 1
            sc, err, _ = await evaluate_point(
                mcp, ctx, q, f"probe_{n}_{frac:g}", profile, plan, domains=domains)
            if best is None or sc < best[0]:
                best = (sc, err, dict(q), list(d), frac)
    # LLM 完整初值（1.0 倍）作为额外候选——探测网格只覆盖到 0.5 倍，
    # 大跳目标从未上场，局部半程最优会被误当成整段最优。
    if targets:
        q = dict(base)
        for k in keys:
            if k in targets:
                try:
                    q[k] = _clip(float(targets[k]), k)
                except (TypeError, ValueError):
                    pass
        if any(abs(q[k] - base[k]) > 0 for k in keys):
            n += 1
            sc, err, _ = await evaluate_point(
                mcp, ctx, q, f"probe_llm_{int(time.time())}",
                profile, plan, domains=domains)
            print(f"         [probe] LLM 初值候选：loss {sc:.4f}"
                  f"（当前点 {sc0:.4f}）{' ← 采纳' if best is None or sc < best[0] else ''}")
            if best is None or sc < best[0]:
                best = (sc, err, dict(q), ["llm"], 1.0)
    # 恢复基线
    for k, v in base.items():
        await mcp.setp(ctx, k, v)
    if best is None:
        return None
    gain = (sc0 - best[0]) / max(abs(sc0), 1e-12)
    print(f"         [probe] {len(keys)} 参数 × {len(scales)} 尺度 × {len(dirs)} 方向"
          f"{' + LLM 初值' if targets else ''}"
          f" → 最优 {best[3]}×{best[4]:g}：loss {sc0:.4f}→{best[0]:.4f}"
          f"（{gain:+.1%}）")
    return {"params": best[2], "loss": best[0], "err": best[1],
            "direction": best[3], "scale": best[4], "gain": gain,
            "base_loss": sc0}

async def cross_validate(mcp: "McpClient", ctx, state: dict,
                         domains=("iv", "cv"), max_params: int = 6,
                         grid_pairs: int = 1) -> dict:
    """交叉验证（2026-11-05）：C1 单参数分类 + C2 双域耦合扫。

    C1：对同一参数做 +10% 扰动，**分别**测两个域的误差响应 Δiv/Δcv：
        - 只一个域响应 → 该域单边敏感（另一个域应妥协）
        - 两个域都响应 → 双域敏感（方向可能冲突，需要 C2 联合）
    C2：只对「双域敏感」的已知组合对（combos.json ∩ both）做 3×3 小网格，
        目标取两域误差的最大值（“都不差”优先于“平均好”）。

    成本：C1 ≈ 1 + N×2 次评估；C2 每对 9 次。默认 N=6、1 对 ≈ 25 次评估。
    返回 {"sens": {...}, "pairs": [...], "best": {...} | None}。
    """
    _prof = state.get("dataset_profile")
    _plan = state.get("plan") or {}
    sens = {}
    try:
        # 候选：共享参数 + 两域 stage 实际用到的参数
        cand = set(DOMAIN_SHARED)
        for g in (_plan.get("stage_order") or []):
            if isinstance(g, (list, tuple)):
                cand.update(str(x) for x in g)
        cand = [p for p in cand if bounds_for(p)][:max_params]
        if not cand:
            return {"sens": {}, "pairs": [], "best": None}

        async def _dom_err(dom: str) -> float | None:
            _, per = await mcp.view_pages(ctx, _prof, domains={dom})
            vals = list(per.values())
            return sum(vals) / len(vals) if vals else None

        base = {d: await _dom_err(d) for d in domains}
        print(f"         [cross] 基线：" + "，".join(
            f"{d}={v if v is None else round(v, 4)}" for d, v in base.items()))
        for p in cand:
            v0 = await mcp.getp(ctx, p)
            if v0 is None:
                continue
            b = bounds_for(p)
            dlt = abs(v0) * 0.1 or ((b[1] - b[0]) * 0.05 if b else 0)
            if dlt <= 0:
                continue
            await mcp.setp(ctx, p, _clip_domain(v0 + dlt, p))
            try:
                cur = {d: await _dom_err(d) for d in domains}
            finally:
                await mcp.setp(ctx, p, v0)
            delta = {d: (None if (cur[d] is None or base.get(d) is None)
                         else cur[d] - base[d]) for d in domains}
            tol_s = float(cfg("search", "cross_sens_tol", default=0.005))
            # 敏感性看 |Δ|：改善（负）和恶化（正）都说明该参数在该域有响应。
            # 旧版只判正 Δ，实测中 cgdo 对 CV 的 Δ=-0.0953（改善 9.5%）
            # 被判 none，导致“双域敏感”永远识别不出来。
            hit = {d: (isinstance(delta[d], (int, float)) and abs(delta[d]) > tol_s)
                   for d in domains}
            if all(hit.values()) and len(domains) == 2:
                cls = "both"
            elif any(hit.values()):
                cls = [d for d in domains if hit[d]][0]
            else:
                cls = "none"
            sens[p] = {"delta": {d: (None if delta[d] is None else
                                      round(delta[d], 4)) for d in domains},
                       "class": cls}
            print(f"         [cross] {p}: Δ="
                  + "，".join(f"{d} {delta[d]:+.4f}" if isinstance(delta[d], (int, float))
                              else f"{d} —" for d in domains)
                  + f" → {cls}")
        # C2：双域敏感的组合对
        both = {p for p, r in sens.items() if r["class"] == "both"}
        pairs = [c for c in load_combos()
                 if isinstance(c, dict) and set(c.get("params") or []) <= both
                 and len(c.get("params") or []) >= 2][:grid_pairs]
        best = None
        for c in pairs:
            keys = list(c["params"])
            if not all(bounds_for(k) for k in keys):
                continue
            orig, axes = {}, {}
            for k in keys:
                v = await mcp.getp(ctx, k)
                orig[k] = float(v)
                axes[k] = sorted({_clip_domain(float(v) * m, k)
                                  for m in (1.0, 1.5, 2.0)})
            import itertools
            for combo in itertools.product(*axes.values()):
                q = dict(zip(axes, combo))
                for k, v in q.items():
                    await mcp.setp(ctx, k, v)
                es = {d: await _dom_err(d) for d in domains}
                if any(v is None for v in es.values()):
                    continue
                score = max(es.values())
                if best is None or score < best[0]:
                    best = (score, dict(q), dict(es))
            for k, v in orig.items():          # 恢复原参数
                await mcp.setp(ctx, k, v)
            _bestq = (None if best is None else
                      {k: f"{float(v):.3g}" for k, v in best[1].items()})
            print(f"         [cross] C2 {'/'.join(keys)}：最佳 {_bestq}")
        return {"sens": sens, "pairs": [c.get("params") for c in pairs],
                "best": (None if best is None else
                         {"params": best[1], "err": {k: round(v, 4) for k, v in best[2].items()},
                          "score": round(best[0], 4)})}
    except Exception as e:
        print(f"         [cross] ⚠️ 交叉验证失败（忽略）：{type(e).__name__}: {e}")
        return {"sens": sens, "pairs": [], "best": None}

def _ig_log_stats(state: dict) -> tuple:
    """IG 域对数口径：(均值, 最差值)；无数据返回 (None, None)。

    IG 电流跨 9 个数量级，线性误差被大电流点主导；搜索与验收都应对数口径。
    """
    m = state.get("ig_metrics") or {}
    vals = [float(v) for v in m.values() if isinstance(v, (int, float))]
    if not vals:
        return None, None
    return sum(vals) / len(vals), max(vals)

def _gate_page_worst(per, dom: str, log_metrics=None) -> float:
    """本域最差页；亚阈页（`Id_Vg@vds=*`）改用亚阈 log-RMS 判定。

    线性误差在亚阈低电流段被大电流段稀释（实测 Id_Vg@vds=0.1 线性 0.37，
    亚阈对数只有几 %）。gate 若用线性值，会把亚阈页当成“永远未达标”，
    无限挡住切域。
    """
    lm = log_metrics or {}
    # gate/SS 判定用严格段（Vgs < Vth）；拟合目标才用含过渡段的 sub_valid。
    sub = lm.get("sub_strict") or lm.get("sub_valid") or {}
    vals = []
    for p, v in (per or {}).items():
        if not isinstance(v, (int, float)) or _domain_of_page(p) != dom:
            continue
        _v = float(v)
        m = re.match(r"Id_Vg@vds=(.+)", str(p))
        if m:
            lr = sub.get(f"Id@vds={m.group(1)}")
            if lr:
                _v = min(_v, float(lr[0]) / 100.0)
        vals.append(_v)
    return max(vals, default=0.0)

def _domain_gate(state: dict, stages: list) -> dict | None:
    """大回环开关（2026-11-05，分支：search.nested_domain_gate）。

    与小回环（fit→check→decide 的 stage 级动作）同构：
    本域全部 stage 都访问过 = 小回环跑完一轮 → 交给域级 gate 决定
    「切下一域 / 回访旧域 / 结束」。返回 None 表示未触发（域内还没跑完
    或开关关闭），调用方保持现有行为。
    """
    if not cfg("search", "nested_domain_gate", default=False):
        return None
    visited = set(int(x) for x in (state.get("visited_stages") or []))
    st = int(state.get("stage", 0))
    if st >= len(stages) or not stages:
        return None
    cur_dom = _domain_of_stage(stages[st][0],
                               stages[st][1] if len(stages[st]) > 1 else None)
    order = domain_order()
    dom_stages = [i for i, s in enumerate(stages)
                  if _domain_of_stage(s[0], s[1] if len(s) > 1 else None) == cur_dom]
    if not dom_stages:
        return None
    de = state.get("domain_errors") or {}
    base = state.get("domain_baseline") or {}
    _cur = de.get(cur_dom)
    # 误差已足够好（≤ domain_exit_pct）且页级不崩时允许提前结束本域：
    # 剩余 stage 的边际收益低于切到下一域；跨域后仍可由回访补。
    # 页级门必须一起看：CV 实测域均值 0.1367 ≤0.15 但 Cgd 页 0.2315，
    # 提前结束会跳过 cgdl/vdsatcv 形状阶段，Cgd 永远修不下去。
    # r167：亚阈参数阶段用独立收敛线（默认 5% 亚阈对数），不套用 0.15。
    _subth = _subth_params(state.get("plan") or {})
    _st_ps = set(stages[st][1] or []) if len(stages[st]) > 1 else set()
    _in_subth_stage = bool(_subth and (_st_ps & _subth))
    _exit = float(cfg("search", "subth_exit_pct" if _in_subth_stage
                      else "domain_exit_pct",
                      default=0.05 if _in_subth_stage else 0.15))
    _pg = float(cfg("search", "page_gate_threshold", default=0.12))
    _per_exit = state.get("per_page") or {}
    _worst_exit = _gate_page_worst(_per_exit, cur_dom,
                                   state.get("log_metrics"))
    # IG 域的域/页级门用对数口径（与搜索一致）；无对数数据时回退线性。
    _gate_cur, _gate_worst = _cur, _worst_exit
    _gate_kind = "线性"
    if cur_dom == "ig":
        _ig_avg, _ig_worst = _ig_log_stats(state)
        if _ig_avg is not None:
            _gate_cur, _gate_worst = _ig_avg, _ig_worst
            _gate_kind = "对数"
    _good = (isinstance(_gate_cur, (int, float)) and _gate_cur <= _exit
             and isinstance(_gate_worst, (int, float))
             and _gate_worst <= _pg)
    missing = [i for i in dom_stages if i not in visited]
    if missing and not _good:
        return None          # 本域还有 stage 没访问过 → 小回环继续
    # L2 · domain_check（2026-11-05 r5）：结构上访问完不算收敛——
    # 本域误差若仍明显差于进入时的基线，说明本域没提好，不切域。
    # （误差已 ≤ domain_exit_pct 时豁免：允许跳出，见上。）
    _b = (base.get(cur_dom) or {}).get("avg")
    _dtol = float(cfg("search", "domain_conv_tol", default=0.02))
    if (not _good and isinstance(_cur, (int, float))
            and isinstance(_b, (int, float)) and _b > 0
            and _cur > _b * (1 + _dtol)):
        return None          # 本域误差高于基线 → 域未收敛，继续本域
    # 本域完成：按 domain_order 找下一域
    idx = order.index(cur_dom) if cur_dom in order else len(order)
    for d in order[idx + 1:]:
        nxt = [i for i, s in enumerate(stages)
               if _domain_of_stage(s[0], s[1] if len(s) > 1 else None) == d]
        if nxt:
            if missing:
                _why = (f"本域 {cur_dom} err={float(_gate_cur):.4f}"
                        f"（{_gate_kind}）≤ {_exit:g}，"
                        f"提前结束（剩余 stage {missing} 留给回访）→ 切到 {d}")
            else:
                _why = (f"本域 {cur_dom} 的 {len(dom_stages)} 个 stage "
                        f"已全部访问 → 切到 {d}")
            return {"stage": nxt[0], "domain": d, "why": _why}
    # 没有后续域：若有旧域恶化，回访最差域（force_joint 由 decide 处理）
    de = state.get("domain_errors") or {}
    base = state.get("domain_baseline") or {}
    tol = float(cfg("search", "feedback_tol", default=0.02))
    worse = [(d, de.get(d, 0) - (base.get(d) or {}).get("avg", 0))
             for d in de if d in base and isinstance((base.get(d) or {}).get("avg"),
                                                     (int, float))
             and de.get(d, 0) > (base.get(d) or {}).get("avg") * (1 + tol)]
    if worse:
        d_worst, delta = max(worse, key=lambda kv: kv[1])
        rb = dict(state.get("domain_rollback") or {})
        if int(rb.get(d_worst, 0)) < int(cfg("search", "domain_rollback_budget", default=2)):
            rb[d_worst] = int(rb.get(d_worst, 0)) + 1
            tgt = [i for i, s in enumerate(stages)
                   if _domain_of_stage(s[0], s[1] if len(s) > 1 else None) == d_worst]
            if tgt:
                return {"stage": tgt[0], "domain": d_worst,
                        "why": f"全部域完成但 {d_worst} 恶化 {delta:+.3f} → 回访"
                               f"（预算 {rb[d_worst]}）", "rollback": rb}
    # r18 · 页级门：本域聚合达标不代表页级达标（内部实验：CV 均值 0.245，
    # 但 cgd_vds15/20/40 = 0.60/0.60/0.51）。页级未过时不结束大回环，
    # 返回 None 交回小回环，让 decide 按页级诊断继续精修本域。
    _per_now = state.get("per_page") or {}
    _pg = float(cfg("search", "page_gate_threshold", default=0.12))
    _worst = _gate_page_worst(_per_now, cur_dom,
                              state.get("log_metrics"))
    # IG 域同样用对数口径判定页级门（线性被大电流点主导）。
    if cur_dom == "ig":
        _ia_end, _iw_end = _ig_log_stats(state)
        if _ia_end is not None:
            _worst = _iw_end
    if _worst > _pg:
        return None
    return {"stage": None, "domain": None, "why": f"全部域完成（{cur_dom} 是最后一域）"}

def _domain_complete(state: dict, stages: list, dom: str) -> bool:
    """r51：某域是否完成（域锁与域 gate 共用判据）。

    完成 = 本域全部 stage 已访问 且 域误差不高于进入基线×(1+domain_conv_tol)；
    或本域误差 ≤ domain_exit_pct（允许提前结束本域，剩余 stage 留给回访）。
    不在这里检查页级门（页级门由 decide 的 finish/QA 路径单独兜底）。
    """
    try:
        visited = set(int(x) for x in (state.get("visited_stages") or []))
        dom_stages = [i for i, s in enumerate(stages)
                      if _domain_of_stage(s[0], s[1] if len(s) > 1 else None) == dom]
        if not dom_stages:
            return False
        de = state.get("domain_errors") or {}
        cur = de.get(dom)
        exit_pct = float(cfg("search", "domain_exit_pct", default=0.15))
        pg = float(cfg("search", "page_gate_threshold", default=0.12))
        # IG 域用对数口径（与搜索一致）；无对数数据时回退线性。
        if dom == "ig":
            _ia, _iw = _ig_log_stats(state)
            if _ia is not None and _ia <= exit_pct and _iw <= pg:
                return True
        per = state.get("per_page") or {}
        worst = _gate_page_worst(per, dom, state.get("log_metrics"))
        if (isinstance(cur, (int, float)) and cur <= exit_pct
                and worst <= pg):
            return True
        if any(i not in visited for i in dom_stages):
            return False
        base = state.get("domain_baseline") or {}
        b = (base.get(dom) or {}).get("avg")
        tol = float(cfg("search", "domain_conv_tol", default=0.02))
        if (isinstance(cur, (int, float)) and isinstance(b, (int, float))
                and b > 0 and cur > b * (1 + tol)):
            return False
        # 基线未恶化还不够：页级未过时不算完成，避免单 stage 域
        # （如 S 只有 s:rsc+rdc）在误差远未达标时被跨域放行。
        if worst > pg:
            return False
        return True
    except Exception:
        return False

def _outside_plan_window(q: dict) -> tuple[bool, str]:
    """候选是否越出 plan 给出的搜索窗口（先验）。

    窗口是建议、不是硬边界（先验可能估窄），但**越界需要明显更大的改善**才接受，
    否则搜索会顺着误差的平坦方向把参数推出物理区（实测 vsat 2.8e5 → 1.43e6，
    每步只降 1–3%，最终速度饱和关闭、误差反弹）。
    返回 (越界?, 说明)。
    """
    for k, v in q.items():
        pb = _SEARCH_BOUNDS.get(k)
        if pb and not (pb[0] <= v <= pb[1]):
            return True, f"{k}={v:.4g}∉[{pb[0]:.4g},{pb[1]:.4g}]"
    return False, ""

def _step_base(value, k: str) -> tuple:
    """返回 (跨度, 步长基数)。跨度取 plan 窗口 ∩ 定义域。

    基数的选择：
      · 当前值与跨度都有 → 取较小者（span 是官方范围，纯用会迈飞）
      · 当前值为 0 → 没有相对尺度可依，用窗口跨度本身。
        曾经的 sp×0.1 让 step 只剩跨度的 1%，从 0 爬到 1e-12 要几十轮。
      · 两者都没有 → 1.0 兜底
    """
    b = bounds_for(k)
    c = abs(value) if value else 0.0
    sp = (b[1] - b[0]) if b else 0.0
    if sp > 0 and c > 0:
        base = min(sp, c)
    elif sp > 0:
        # 0 值参数：用数据反推/plan/默认的量级，而不是知识库跨度（1e-9）。
        # 反推失败时统一用「10% 跨度」（与 scan_coupling_groups 的兜底一致）：
        # 之前用整个跨度，单参数步与联合网格会迈过整个数量级。
        zs = _zero_scale(k)
        base = zs if (isinstance(zs, (int, float)) and zs > 0) else sp * 0.1
    else:
        base = c if c > 0 else 1.0
    return (sp if sp > 0 else base * 10), base

async def scan_coupling_groups(mcp: "McpClient", ctx, state: AgenticState,
                               max_groups: int = 20,
                               domains=None) -> dict:
    """先验耦合组体检：联合扰动确认方向/尺度是否有效。

    r47：扫描按域进行——给定 `domains` 时只扫「参数组归属该域」的组，
    由 fit 在该域首次进入时调用（初模阶段只仿本域，不提前扫其他域）。
    每个域只扫一次，结果按组累积到 state.coupling_scan。

    设计：
      · 候选来自 combos.json；按组参数域过滤；
      · 每组试「先验方向 / 整体反向 / 逐参数翻转」4 个符号组合；
      · 尺度取窗口跨度的 10% 和 50%（覆盖饱和/死区的大步）；
      · 用该组所属域的 loss 判断相对改善（>2% 算有效）；
      · 扫描后恢复参数，不污染后续 fit。
    """
    combos = load_combos()
    profile = state.get("dataset_profile") or {}
    families = set(_families_from_facts(profile) if profile else [])
    plan = state.get("plan") or {}
    curves = state.get("data_curves") or {}
    out = {}
    for c in combos:
        if not isinstance(c, dict):
            continue
        params = [p for p in (c.get("params") or []) if bounds_for(p)]
        if len(params) < 2:
            continue
        if families and c.get("family") and c["family"] not in families:
            continue
        # r47：只扫当前域的组（初模阶段不提前扫其他域）
        _dom_of_group = _domain_of_params(params)
        if domains and _dom_of_group not in domains:
            continue
        if len(out) >= max_groups:
            break
        key = "+".join(params)
        if key in out:
            continue
        orig = {}
        for p in params:
            v = await mcp.getp(ctx, p)
            if v is None:
                break
            orig[p] = float(v)
        if len(orig) != len(params):
            continue
        span = {}
        for p in params:
            cur = abs(orig[p])
            b = bounds_for(p)
            if cur > 0:
                # 非 0 参数：按当前值归一化（10%/50% 即 0.1x/0.5x）
                span[p] = cur
            elif b and (b[1] - b[0]) > 0:
                # 0 值参数：优先用数据反推/plan/默认量级，回退窗口 10%
                zs = _zero_scale(p, curves)
                span[p] = (zs if (isinstance(zs, (int, float)) and zs > 0)
                           else (b[1] - b[0]) * 0.1)
            else:
                d = abs(float((kb_params().get(p) or {}).get("default") or 0.0))
                span[p] = d if d > 0 else 1.0
        # ⛔ 2026-10-31 口径修正：旧版用「知识库窗口跨度」当尺度，
        # bdosi（当前 1、窗口 0~100）被 50% 推到 51，评估结果失真。
        # 现在按当前值/默认值归一化，避免量级不同的参数被同一百分比误伤。
        # 扫描只算 err（plan=None → 不导出曲线）：形状由 fit/check 负责，
        # 把每组 20s 的 save+ssh 省掉，45 次从 ~16 分钟降到 ~2–3 分钟。
        # 域过滤：该组参数的效应主要在所属域；初模/单域评估只测本域页
        # （docs/domain-extraction-flow-2026-11-05.md；跨域冲突留给 fit 的域回检）。
        _scan_dom = {_domain_of_params(params)}
        base_sc, _, _ = await evaluate_point(
            mcp, ctx, dict(orig), f"scan_base_{len(out)}", profile, None,
            domains=_scan_dom)
        if not math.isfinite(float(base_sc)):
            # 基线本身不可仿真（NaN/缺失）：整组跳过，不评估候选。
            print(f"         [scan] {key}：基线不可仿真（NaN/缺失）→ 跳过")
            for p, v in orig.items():
                await mcp.setp(ctx, p, v)
            out[key] = {"params": params, "effective": False, "direction": None,
                        "step_frac": None, "delta": 0.0, "base_loss": None,
                        "best_loss": None, "snapshot": dict(orig),
                        "best_params": None, "skipped": "base_nan"}
            continue
        d0 = [int((c.get("direction") or {}).get(p, 1)) for p in params]
        dirs = [d0, [-x for x in d0]]
        if len(d0) >= 2:
            f1 = list(d0); f1[0] = -f1[0]; dirs.append(f1)
            fa = [-x for x in d0]; fa[0] = -fa[0]; dirs.append(fa)
        uniq = []
        for d in dirs:
            if d not in uniq:
                uniq.append(d)
        best = None
        for frac in (0.1, 0.5):
            for d in uniq:
                q = dict(orig)
                for p, sgn in zip(params, d):
                    q[p] = _clip(orig[p] + sgn * frac * span[p], p)
                if all(abs(q[p] - orig[p]) <= 0 for p in params):
                    continue
                sc, err, _ = await evaluate_point(
                    mcp, ctx, q, f"scan_{len(out)}_{frac:g}", profile, None,
                    domains=_scan_dom)
                if not math.isfinite(float(sc)):
                    continue          # 坏参数点不参与 best
                if best is None or sc < best[0]:
                    best = (sc, err, d, frac, dict(q))
        # 网格只有 0.1/0.5 两档尺度，最优常落在边界（CV 实测：vdsatcv
        # 最优在 50±50% 之外）。沿 best 方向外推 2×/4×，再对尺度细化
        # 0.5×，最多两轮；结果写回 best（含 best_params）。
        if best is not None:
            _d_best = best[2]
            for _round in range(2):
                _improved = False
                _fracs = [best[3] * 2.0, best[3] * 4.0]
                if best[3] * 0.5 >= 1e-4:
                    _fracs.append(best[3] * 0.5)
                for f2 in _fracs:
                    q = dict(orig)
                    for p, sgn in zip(params, _d_best):
                        q[p] = _clip(orig[p] + sgn * f2 * span[p], p)
                    if all(q[p] == orig[p] for p in params):
                        continue
                    sc, err, _ = await evaluate_point(
                        mcp, ctx, q, f"scan_{len(out)}_r{_round}_f{f2:g}",
                        profile, None, domains=_scan_dom)
                    if not math.isfinite(float(sc)):
                        continue
                    if sc < best[0]:
                        best = (sc, err, _d_best, f2, dict(q))
                        _improved = True
                if not _improved:
                    break
        delta = ((base_sc - best[0]) / max(abs(base_sc), 1e-12)) if best else 0.0
        eff = bool(best and delta > 0.02)
        out[key] = {
            "params": params, "effective": eff,
            "direction": dict(zip(params, best[2])) if best else None,
            "step_frac": best[3] if best else None,
            "delta": delta,
            "base_loss": base_sc,
            "best_loss": best[0] if best else None,
            "snapshot": dict(orig),
            # 实测最优点（绝对参数值）：组合步直接评估这个点，避免按
            # 窗口跨度重新试探走到完全不同的位置。
            "best_params": dict(best[4]) if best else None,
        }
        print(f"         [scan] {key} base={base_sc:.4f} "
              f"best={best[0]:.4f} Δ={delta:+.1%} "
              f"{'有效' if eff else '无效'}")
        for p, v in orig.items():
            await mcp.setp(ctx, p, v)
    return out

def _feature_improvement(old_shape, new_shape, plan) -> tuple | None:
    """比较两次评估的特征偏离 → (最大相对改善, 特征名)。

    improve > 0 表示新点让该特征更接近 target（以 target 为尺度）。
    用于识别「形状更对、但整体 loss 略差」的试探，避免它们被静默丢弃。
    """
    obj = (plan or {}).get("objective") or {}
    terms = {t.get("feature"): t.get("target")
             for t in (obj.get("terms") or []) if isinstance(t, dict)}
    old = (old_shape or {}).get("features") or {}
    new = (new_shape or {}).get("features") or {}
    best = None
    for f, tgt in terms.items():
        if not isinstance(tgt, (int, float)) or abs(float(tgt)) < 1e-30:
            continue
        a, b = old.get(f), new.get(f)
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            continue
        imp = (abs(float(a) - float(tgt)) - abs(float(b) - float(tgt))) / abs(float(tgt))
        if best is None or imp > best[0]:
            best = (imp, f)
    return best

async def bounded_pattern_search(mcp: "McpClient", ctx, keys: list, tag: str,
                                 max_rounds: int = 3,
                                 profile: dict | None = None,
                                 plan: dict | None = None,
                                 combos: list | None = None,
                                 coupling_scan: dict | None = None,
                                 step_frac_override: float | None = None,
                                 stage_params: list | None = None,
                                 domains=None) -> dict:
    """两段式搜索：先把单参数榨到极限，再尝试已知的耦合组合。

    阶段 1（坐标步）：每次只动一个参数，± 各试一次，同一基点择优。
    阶段 2（组合步）：仅当坐标步最后一轮没有改善时，才尝试 combos 里
      参数全部落在当前子集内的组合，同方向、半步长。
    组合只是候选：不适用或没改善就放弃，不影响结果。
    """
    cur = {}
    for k in keys:
        v = await mcp.getp(ctx, k)
        b = bounds_for(k)
        cur[k] = v if v is not None else ((b[0] + b[1]) / 2 if b else 0.0)
    # 组合步可能用到 stage 内但未被 LLM 选进坐标步的参数（如 ua）：
    # 把它们的当前值也读进来，供组合步/联合网格使用（坐标步仍只走 keys）。
    for k in (stage_params or []):
        if k in cur or not bounds_for(k):
            continue
        v = await mcp.getp(ctx, k)
        b = bounds_for(k)
        cur[k] = v if v is not None else ((b[0] + b[1]) / 2 if b else 0.0)
    if max_rounds is None:
        max_rounds = int(cfg("search", "rounds", default=3))
    step_frac = (float(cfg("search", "step_frac", default=0.10))
                 if step_frac_override is None else float(step_frac_override))
    # 步长基于「当前值」与「范围跨度」的较小者：
    # 官方范围常常是 0~inf，纯按跨度算步子会迈飞；纯按当前值算又会越界。
    span, step = {}, {}
    for k in cur:
        span[k], _base = _step_base(cur[k], k)
        step[k] = step_frac * _base

    # ── 多起点：当前点 + 第一个参数的 0.8/1.2 倍（最多 3 个起点）──
    # 坐标搜索是贪心的，从单点出发容易卡在局部最优；先选起点再细化。
    starts = [(dict(cur), "当前点")]
    if keys:
        k0 = keys[0]
        _b0 = bounds_for(k0)          # plan 窗口 ∩ 定义域
        for mult in (0.8, 1.2):
            q = dict(cur)
            _v = cur[k0] * mult
            # ⭐ 多起点是「主动生成候选」，必须遵守 plan 的数据驱动窗口：
            # 坐标步允许越界（先验可能估窄），但起点越界会被直接选为基点，
            # 先验就失去了意义。iv_step10 实测：voff ×1.2 = −3.237（窗口下限
            # −3.1）被选为起点 → Vth 偏负 → 亚阈移出扫描 → nfactor J≈0 →
            # 代码误判 stage 0 无效，SS=873 mV/dec 一直没修。
            if _b0:
                _v = min(max(_v, _b0[0]), _b0[1])
            q[k0] = _clip(_v, k0)
            if q[k0] != cur[k0]:
                starts.append((q, f"{k0}×{mult}"))
    best = None
    for i, (s, label) in enumerate(starts):
        sc, err, sh = await evaluate_point(
            mcp, ctx, s, f"{tag}_s{i}", profile, plan, domains=domains)
        print(f"         [start{i}] {label} loss={sc:.4f} err={err}")
        if best is None or sc < best[0]:
            best = (sc, err, sh, s)
    best_loss, best_err, best_shape, cur = best
    if len(starts) > 1:
        print(f"         起点择优：loss={best_loss:.4f}（共 {len(starts)} 个起点）")

    # ── 组合步（前置 + 后置）──
    # 2026-10-31：强耦合对不能等坐标步把单参数推到局部最优。旧的「坐标步榨干
    # 之后才组合」会让 cgdo 先到一个补偿点，cgdl 再动就被这个折中点限制住
    # （cv_retry5：cgd_ratio 卡在 1.05）。现在阶段开始先联合试一次，坐标步之后
    # 再试一次（单参数步可能又破坏耦合）。
    async def _try_combos(cur, best_loss, best_err, best_shape, tag_suffix):
        tried = accepted = 0
        if not combos:
            return cur, best_loss, best_err, best_shape, tried, accepted
        # 按数据域过滤：纯 CV 数据里 dc_iv/pulse 的耦合对不触发。
        families = set(_families_from_facts(profile) if profile else [])
        # 坐标步的 keys 只是 LLM 按 J 选的单参数子集；组合步不应被它限制——
        # 只要 scan 判该组合有效且参数都属于当前 stage，就应成为候选
        # （J 测不出 ua 的效应，但 scan 的 u0+ua 是实测有效的）。
        _stage_all = set(stage_params or keys)
        applicable = [
            c for c in combos
            if isinstance(c, dict)
            and len(c.get("params") or []) >= 2
            and (set(c.get("params") or []) <= set(keys)
                 or (set(c.get("params") or []) <= _stage_all
                     and bool((coupling_scan or {}).get(
                         "+".join(c.get("params") or []), {}).get("effective"))))
            and (not families or not c.get("family") or c["family"] in families)
        ]
        # 按官方提取步骤的优先级尝试（priority 越小越先）。
        applicable.sort(key=lambda c: c.get("priority", 99))
        if applicable:
            print(f"         [{tag_suffix}] 组合调参：{len(applicable)} 组候选")
        for c in applicable:
            tried += 1
            best_local = None
            # 体检结果优先：无效组直接跳过；有效组用扫描确认的方向/尺度。
            rec = (coupling_scan or {}).get("+".join(c["params"]))
            if rec and not rec.get("effective"):
                print(f"         [combo] 跳过无效组 {'/'.join(c['params'])}"
                      f"（scan Δ={rec.get('delta', 0):+.1%}）")
                continue
            direction = ((rec or {}).get("direction")
                         or c.get("direction") or {})
            frac = (rec or {}).get("step_frac")
            # scan 已给出每参数的有效方向（direction），反方向扫过且无效，
            # 不必再试；只有无 scan 记录时才正反两个方向都试。
            _signs = (1,) if (rec and rec.get("direction")) else (1, -1)
            # scan 已实测的最优点优先：组合步必须与 scan 对齐。
            # scan 的尺度是「当前值 × frac」；旧组合步用窗口跨度 × frac，
            # 会走到完全不同的点（CV 的 cgdl+vdsatcv：scan best 0.102，
            # 组合步 1.575）。有 best_params 时直接评估该点。
            _qcands = []
            _bp = (rec or {}).get("best_params")
            if _bp:
                _q = dict(cur)
                for k in c["params"]:
                    if k in _bp:
                        _q[k] = _clip(float(_bp[k]), k)
                if any(_q[k] != cur[k] for k in c["params"]):
                    _qcands.append(("scan", 1, _q))
            for sign in _signs:
                q = dict(cur)
                for k in c["params"]:
                    d = direction.get(k, 1)
                    if frac:
                        # 与 scan 同尺度：当前值 × frac（0 值参数用窗口兜底）
                        _sc_k = (abs(cur[k]) if abs(cur[k]) > 1e-30
                                 else span[k])
                        delta = _sc_k * frac
                    else:
                        delta = step[k] * 0.5   # 无体检记录时保持旧半步长
                    q[k] = _clip(cur[k] + sign * d * delta, k)
                if all(q[k] == cur[k] for k in c["params"]):
                    continue
                _qcands.append(("dir", sign, q))
            for _kind, sign, q in _qcands:
                sc, err, sh = await evaluate_point(
                    mcp, ctx, q,
                    f"{tag}_{tag_suffix}{tried}_{_kind}{sign:+d}",
                    profile, plan, domains=domains)
                # scan 已证明方向有效；整步长被护栏拒绝时先减半再试一次，
                # 而不是预先缩小所有组合步。
                if sh.get("guard_violations") and frac and _kind == "dir":
                    print(f"         [combo:{tag_suffix}] 护栏拒绝 "
                          f"{sh['guard_violations']} → 半步重试")
                    q2 = dict(cur)
                    for k in c["params"]:
                        d = direction.get(k, 1)
                        _sc_k = (abs(cur[k]) if abs(cur[k]) > 1e-30
                                 else span[k])
                        q2[k] = _clip(cur[k] + sign * d * _sc_k * frac * 0.5, k)
                    if all(q2[k] == cur[k] for k in c["params"]):
                        continue
                    sc, err, sh = await evaluate_point(
                        mcp, ctx, q2,
                        f"{tag}_{tag_suffix}{tried}_{_kind}{sign:+d}_h",
                        profile, plan, domains=domains)
                    q = q2
                if sh.get("guard_violations"):
                    print(f"         [combo:{tag_suffix}] 拒绝违反护栏的候选 "
                          f"{sh['guard_violations']}")
                    continue
                _lbl = "scan-best" if _kind == "scan" else (
                    f"{'+' if sign > 0 else '-'}")
                print(f"         [combo:{tag_suffix}] {'/'.join(c['params'])}"
                      f"{_lbl} loss={sc:.4f}")
                if best_local is None or sc < best_local[0]:
                    best_local = (sc, err, sh, q)
            if best_local:
                _out, _why = _outside_plan_window(best_local[3])
                _thr = float(cfg("search", "out_window_gain", default=0.05))
                _gain = (best_loss - best_local[0]) / max(abs(best_loss), 1e-12)
                if _out and _gain < _thr:
                    print(f"         [combo:{tag_suffix}] 拒绝越界组合 {_why}"
                          f"（改善 {_gain:+.1%} < {_thr:.0%}）")
                    best_local = None
            if best_local and best_local[0] < best_loss:
                best_loss, best_err, best_shape, cur = best_local
                accepted += 1
                print(f"         接受组合 {'/'.join(c['params'])}"
                      f"（loss={best_loss:.4f}）")
        return cur, best_loss, best_err, best_shape, tried, accepted

    # ① 前置：先让强耦合对联合调一次，再进单参数步
    cur, best_loss, best_err, best_shape, _t_pre, _a_pre = await _try_combos(
        cur, best_loss, best_err, best_shape, "pre")

    # ── 阶段 1：坐标步，逐参数榨到极限 ──
    accepted_log, rejected, halved = [], 0, 0
    # 宽松接受带（2026-11-02）：loss 变差 ≤5% 也临时接受，允许「先变差再变好」
    # 的探路（如 u0↓ + vsat↑ 只有同时到位才改善）。连续 2 次没回到严格最优点
    # 就回退，防止一路漂移。
    _strict = (best_loss, best_err, best_shape, dict(cur))
    _loose_streak = 0
    tradeoffs = []          # 特征显著改善但 loss 变差的试探，供 decide 参考
    expand_rounds = 0
    last_improved = True
    for rnd in range(1, max_rounds + 1):
        improved = False
        for k in keys:
            # 同一基点，两个方向各试一次，取更好的那个再决定是否接受。
            base = float(cur[k])
            best_local = None      # (loss, err, shape, candidate)
            for sign in (1, -1):
                q = dict(cur)
                q[k] = _clip(base + sign * step[k], k)
                if q[k] == base:
                    continue
                sc, err, sh = await evaluate_point(
                    mcp, ctx, q, f"{tag}_r{rnd}_{k}_{sign:+d}", profile, plan,
                    domains=domains)
                if sh.get("guard_violations"):
                    print(f"         [r{rnd}] {k}{'+' if sign > 0 else '-'} "
                          f"拒绝违反护栏的候选 {sh['guard_violations']}")
                    continue
                print(f"         [r{rnd}] {k}{'+' if sign > 0 else '-'} {base:.4g}→{q[k]:.4g} "
                      f"loss={sc:.4f} err={err}")
                if best_local is None or sc < best_local[0]:
                    best_local = (sc, err, sh, q)
            if best_local:
                # 越出 plan 窗口的候选需要 ≥ out_window_gain（默认 5%）的改善才接受。
                # 窗口内的候选维持原逻辑（允许先验估窄时小幅越界）。
                _out, _why = _outside_plan_window(best_local[3])
                _thr = float(cfg("search", "out_window_gain", default=0.05))
                _gain = (best_loss - best_local[0]) / max(abs(best_loss), 1e-12)
                if _out and _gain < _thr:
                    rejected += 1
                    print(f"         [r{rnd}] 拒绝越界候选 {_why}"
                          f"（改善 {_gain:+.1%} < {_thr:.0%}）")
                    continue
            if best_local and best_local[0] < best_loss * 1.05:
                strict = best_local[0] < best_loss
                if strict:
                    _strict = (best_local[0], best_local[1],
                               best_local[2], dict(best_local[3]))
                    _loose_streak = 0
                else:
                    _loose_streak += 1
                    if _loose_streak >= 2:
                        best_loss, best_err, best_shape, cur = _strict
                        _loose_streak = 0
                        improved = False
                        print(f"         [r{rnd}] 连续 2 次宽松接受未回到严格最优点"
                              f" → 回退（loss={best_loss:.4f}）")
                        break
                best_loss, best_err, best_shape, cur = best_local
                improved = True
                accepted_log.append({
                    "p": k,
                    "dir": "+" if best_local[3][k] > base else "-",
                    "loss": round(best_local[0], 4),
                    "loose": not strict,
                })
                print(f"         [r{rnd}] {'接受' if strict else '宽松接受'} {k} → "
                      f"{cur[k]:.4g}（loss={best_loss:.4f}）")
            elif best_local:
                rejected += 1
                # 特征显著改善（>5%）但 loss 只被小幅拖累（恶化 < 改善量的 20%）：
                # 这是「物理上更对、但被标量目标否决」的试探，记录下来供 LLM 判断，
                # 否则它永远看不到这条路。
                _imp = _feature_improvement(best_shape, best_local[2], plan)
                _worse = (best_local[0] - best_loss) / max(abs(best_loss), 1e-30)
                if _imp and _imp[0] > 0.05 and _worse < 0.2 * _imp[0]:
                    tradeoffs.append({
                        "param": k,
                        "feature": _imp[1],
                        "improve": round(_imp[0], 3),
                        "loss_delta": round(_worse, 4),
                        "err": best_local[1],
                    })
                    print(f"         [trade] {k}: {_imp[1]} 改善 {_imp[0]:.1%}，"
                          f"loss 恶化 {_worse:.2%} → 记录（未接受）")
        last_improved = improved
        if not improved:
            for k in keys:
                step[k] *= 0.5
            halved += 1
            print(f"         [r{rnd}] 无改善 → 步长减半")
            # 贴在先验窗口边上还没改善 → 窗口可能估窄了。扩一档再试。
            # 只扩两次：先验可以怀疑，但不能无限制地推翻（定义域仍然兜底）。
            if expand_rounds < 2 and rnd < max_rounds:
                grown = []
                for k in keys:
                    w = _SEARCH_BOUNDS.get(k)
                    if not w:
                        continue
                    v = float(cur[k])
                    outside = v < w[0] or v > w[1]
                    if not outside and min(abs(v - w[0]), abs(w[1] - v)) > step[k] * 0.5:
                        continue
                    nw = expand_window(k, include=v)
                    if not nw:
                        continue
                    grown.append(f"{k}[{w[0]:g},{w[1]:g}]→[{nw[0]:g},{nw[1]:g}]")
                    # 窗口变宽 → 步长按新跨度重算，否则扩张了也迈不出去
                    span[k], _base = _step_base(v, k)
                    step[k] = step_frac * _base
                if grown:
                    expand_rounds += 1
                    print(f"         [r{rnd}] 贴边未改善 → 窗口扩张："
                          + "；".join(grown))
            if all(step[k] < span[k] / 16.0 for k in keys):
                print("         坐标步已到极限")
                break

    # ── 阶段 2：后置组合步（坐标步之后，单参数步可能又破坏耦合）──
    cur, best_loss, best_err, best_shape, _t_post, _a_post = await _try_combos(
        cur, best_loss, best_err, best_shape, "post")
    combo_tried, combo_accepted = _t_pre + _t_post, _a_pre + _a_post

    # 最后一轮试探可能已把模型改成「未接受」的参数，必须把最优解写回
    for k, v in cur.items():
        await mcp.setp(ctx, k, v)
    print(f"         搜索完成：loss={best_loss:.4f} err={best_err} params={cur}"
          f"{f'（组合 {combo_accepted}/{combo_tried}）' if combo_tried else ''}")
    return {"params": cur, "loss": best_loss, "err": best_err,
            "shape": best_shape,
            "combo": {"tried": combo_tried, "accepted": combo_accepted},
            "search": {
                "accepted": accepted_log,
                "rejected": rejected,
                "step_halved": halved,
                "window_expanded": expand_rounds,
                "combo": {"tried": combo_tried, "accepted": combo_accepted},
                # 形状更对但被标量目标否决的试探（供 decide 判断是否值得大跳）
                "tradeoffs": tradeoffs[:8],
            }}

async def _ensure_data_on_vm(mcp: "McpClient", ctx, project: str) -> str:
    """返回 VM 上可用的数据路径；本地文件先 scp 到工程 user 目录。"""
    path = ctx.get("data_path") or ""
    if not path:
        raise RuntimeError("缺少 data_path")
    if path.startswith("/"):
        return path                      # 已经是 VM 路径
    local = pathlib.Path(path)
    if not local.exists():
        raise RuntimeError(f"数据文件不存在：{path}")
    import subprocess
    ssh_key = str(VM_SSH_KEY)
    remote_dir = f"/tmp/MeqlabProjects/{project}/user"
    remote = f"{remote_dir}/{local.name}"
    subprocess.run(["ssh", "-i", ssh_key, "-o", "StrictHostKeyChecking=no",
                    VM_TARGET, f"mkdir -p {remote_dir}"],
                   check=True, timeout=30)
    subprocess.run(["scp", "-i", ssh_key, "-o", "StrictHostKeyChecking=no",
                    str(local), f"{VM_TARGET}:{remote}"],
                   check=True, timeout=180)
    if not _quiet_mode():
        print(f"         数据已上传：{remote}")
    return remote

def switch_params() -> list:
    """知识库里所有效应开关（is_switch=true），唯一可信的清单。"""
    return [k for k, v in kb_params().items() if v.get("is_switch")]

def ig_param_group() -> list[str]:
    """栅漏电（gate_leakage）参数组，从知识库取，不含开关本身。

    2026-11-06：IG 参数不是二等公民——数据含 IG 页时，初值候选、开关配套、
    IV 核心组、页级诊断、交付快照都必须一视同仁。此前多处手写 4 个参数，
    漏掉 ktgs/ktgd（多温度数据下的结温系数），也漏掉 save_node 白名单
    （交付快照缺 IG 参数，无法复现最终模型，同 r18 的 CV 教训）。
    以知识库 group 为准，新增 IG 参数时无需再逐处补。
    """
    out = []
    for k, v in (kb_params() or {}).items():
        if (isinstance(v, dict) and v.get("group") == "gate_leakage"
                and not v.get("is_switch")):
            out.append(k)
    return out

_SWITCH_COMPANIONS = {
    "fp1mod": ["lfp1", "dfp1", "vofffp1", "adosfp1", "bdosfp1", "qm0fp1"],
    "fp2mod": ["lfp2", "dfp2", "vofffp2", "adosfp2", "bdosfp2", "qm0fp2"],
    "fp3mod": ["lfp3", "dfp3", "vofffp3", "adosfp3", "bdosfp3", "qm0fp3"],
    "fp4mod": ["lfp4", "dfp4", "vofffp4", "adosfp4", "bdosfp4", "qm0fp4"],
    "trapmod": ["rtrap1", "ctrap1", "rtrap2", "ctrap2", "vofftr", "eta0tr"],
    "rdsmod": ["rsc", "rdc", "ns0accs", "ns0accd"],
    "shmod": ["rth0", "cth0"],
    # 与知识库 group=gate_leakage 对齐：结电流密度 + 理想因子 + 温度系数
    "gatemod": ["igsdio", "igddio", "njgs", "njgd", "ktgs", "ktgd"],
    "rgatemod": ["xgw", "rshg"],
}

def _switch_companions(switches: list) -> list:
    """开关试验的配套参数：开关打开后，先给这些参数一次调整机会。

    依据：源码里开关只是 `if (mod==1)` 通路，幅度由配套参数决定
    （如 fp1mod → lfp1/dfp1/vofffp1；gatemod → igsdio/igddio）。
    """
    out = []
    for sw in switches or []:
        for p in _SWITCH_COMPANIONS.get(str(sw), []):
            if p not in out and bounds_for(p):
                out.append(p)
    return out

def _merge_forced_switches(mapping: dict, forced: dict | None) -> dict:
    """r54：显式开关配置覆盖 plan/LLM 建议（forced 优先）。"""
    out = dict(mapping or {})
    out.update({str(k): int(v) for k, v in (forced or {}).items()})
    return out

def _drop_forced_switches(mapping: dict, forced: dict | None) -> tuple[dict, dict]:
    """r54：把 decide 试图改动的显式开关剔除，返回 (保留, 丢弃)。"""
    f = set((forced or {}).keys())
    keep = {k: v for k, v in (mapping or {}).items() if k not in f}
    drop = {k: v for k, v in (mapping or {}).items() if k in f}
    return keep, drop

async def apply_switches(mcp, ctx, mapping: dict) -> dict:
    """把 LLM 给的开关取值落到模型上；不在知识库开关清单里的直接拒绝。

    不在这里维护任何手写开关列表 —— 加一个开关只需改知识库。
    """
    valid = set(switch_params())
    applied, rejected = {}, []
    for p, v in (mapping or {}).items():
        if p not in valid:
            rejected.append(p)
            continue
        try:
            await mcp.setp(ctx, p, int(v))
        except Exception as e:
            rejected.append(f"{p}({type(e).__name__})")
            continue
        # 回读校验：后端 setp 可能返回错误字符串而不抛异常（如参数不在卡里），
        # 不读回会把「没写进去」当成 applied（2026-12-19 实测：开关静默未生效）。
        try:
            got = await mcp.getp(ctx, p)
            if got is None or round(float(got)) != int(v):
                rejected.append(f"{p}(未生效: {got})")
                continue
        except (TypeError, ValueError):
            rejected.append(f"{p}(回读异常)")
            continue
        applied[p] = int(v)
    return {"applied": applied, "rejected": rejected}

def _sync_vm_tools():
    """把 tools/vm_*.py 同步到 VM /tmp。

    agent 每次 ssh 调的是 VM 上的副本；不同步就会出现「本地改了、VM 还在跑
    旧逻辑」且没有任何提示（实测撞过：CURVES 行解析不到）。
    """
    import subprocess
    ssh_key = str(VM_SSH_KEY)
    root = _ROOT_DIR
    # 注：MeQLab 导出工具未随开源包提供（开源版走 HSPICE 后端）；
# 完整 MeQLab 部署可自备 tools/meqlab/{vm_shape,vm_vec}.py，文件缺失时此处静默跳过。
    for f in ("vm_shape.py", "vm_vec.py"):
        src = root / "tools" / "meqlab" / f
        if not src.exists():
            continue
        try:
            subprocess.run(
                ["scp", "-i", ssh_key, "-o", "StrictHostKeyChecking=no",
                 str(src), f"{VM_TARGET}:/tmp/{f}"],
                capture_output=True, text=True, timeout=60)
        except Exception as e:
            print(f"         ⚠️ VM 工具同步失败 {f}：{type(e).__name__}")

def _model_name_from_card(card: str) -> str | None:
    """从模型卡里取第一个 .SUBCKT / .MODEL 名。

    `add_model_source` 的 `model_name` 要的是这个名字（lib 里的 subckt），
    不是模型源名（MeQLab 自动生成的 <name>_N）。传错或不传都会静默返回空。
    """
    import subprocess
    ssh_key = str(VM_SSH_KEY)
    try:
        r = subprocess.run(
            ["ssh", "-i", ssh_key, "-o", "StrictHostKeyChecking=no",
             VM_TARGET,
             f"grep -iE '^[.](subckt|model)' {card} | head -3"],
            capture_output=True, text=True, timeout=20)
    except Exception:
        return None
    for line in (r.stdout or "").splitlines():
        m = re.match(r"\s*[.](?:subckt|model)\s+(\S+)", line, re.I)
        if m:
            return m.group(1)
    return None

def _device_geometry_from_data(data_path: str) -> dict:
    """从数据文件 device=(...) 字段读几何尺寸与温度。

    2026-11-06 数据口径（用户确认）：device 的 w 是【单指宽度】，nf 是指数，
    总栅宽 = w × nf。模型卡按总宽写、nf=1（避免 intrinsic 电荷/电流重复乘 nf，
    见 asmhemt.va QGI/IDS 的 w*nf*l）。

    r19 兼容 Primarius SP 输出：只有 wr（SI 米）时视为总宽，不再乘 nf。
    l 单位 um→m；t 单位摄氏度（与 tnom 同单位，不换算）。
    返回 {w(总宽,m), nf(恒1), l, t, w_finger(单指,m), nf_data}；
    缺失的 key 不出现。
    """
    if not data_path or not os.path.exists(data_path):
        return {}
    try:
        for line in open(data_path, encoding="utf-8", errors="ignore"):
            m = re.search(r"device=\(([^)]*)\)", line)
            if not m:
                continue
            dev = {str(k).lower(): v for k, v in _parse_kv(m.group(1)).items()}
            if "temp" in dev and "t" not in dev:
                dev["t"] = dev["temp"]
            out = {}
            _nf = dev.get("nf")
            nf_data = float(_nf) if isinstance(_nf, (int, float)) and _nf > 0 else 1.0
            if isinstance(dev.get("w"), (int, float)):
                w_finger = float(dev["w"]) * 1e-6          # 单指宽 um → m
                out["w"] = w_finger * nf_data               # 总宽
                out["w_finger"] = w_finger
                out["nf_data"] = nf_data
                if not _quiet_mode():
                    print(f"         （device 单指宽 {w_finger:g}m × nf={nf_data:g}"
                          f" = 总宽 {out['w']:g}m；卡按单指宽+nf 形参写，"
                          f"内部 nf=nf）")
            elif isinstance(dev.get("wr"), (int, float)):
                out["w"] = float(dev["wr"])                 # 已是总宽（米）
                out["w_finger"] = out["w"] / nf_data
                out["nf_data"] = nf_data
            if "w" in out:
                out["nf"] = 1                               # 卡内 nf 恒为 1
            if isinstance(dev.get("l"), (int, float)):
                out["l"] = float(dev["l"]) * 1e-6          # um → m
            elif isinstance(dev.get("lr"), (int, float)):
                out["l"] = float(dev["lr"])                 # 已是米
            if isinstance(dev.get("t"), (int, float)):
                out["t"] = float(dev["t"])
            return out
    except Exception:
        pass
    return {}

def _rewrite_card_geometry(text: str, geo: dict) -> str:
    """改写模型卡几何：SUBCKT w=单指宽、nf=数据指数，内部实例 nf=nf。

    MeQLab 的仿真网表用数据 device 的 w（单指宽）覆盖 SUBCKT 的 w，实例不带
    nf；所以 nf 必须作为 SUBCKT 形参存在，内部 ASMHEMT 实例引用 `nf=nf`，
    否则总宽会少掉 nf 倍（实测：200µm × 6 vs 200µm）。
    纯字符串变换，便于单测。
    """
    nf_data = float(geo.get("nf_data", geo.get("nf", 1)) or 1)
    w_finger = geo.get("w_finger", geo.get("w"))

    def _sub(m):
        line = m.group(0)
        # 兼容 `w=…` 与 `w = …`（write_card 会把参数写成带空格格式）
        if w_finger is not None:
            line = re.sub(r"\bw\s*=\s*[^\s]+", f"w={float(w_finger):g}",
                          line, count=1)
        if "l" in geo:
            line = re.sub(r"\bl\s*=\s*[^\s]+", f"l={geo['l']:g}",
                          line, count=1)
        if re.search(r"\bnf\s*=", line):
            line = re.sub(r"\bnf\s*=\s*[^\s]+", f"nf={nf_data:g}",
                          line, count=1)
        else:
            line = line.rstrip() + f" nf={nf_data:g}"
        return line

    text = re.sub(r"^\.SUBCKT[^\n]*$", _sub, text, count=1, flags=re.M)
    # 内部实例：已有 nf=… → nf=nf；没有则补上
    if re.search(r"\bASMHEMT_INT\b", text):
        text = re.sub(r"(\bASMHEMT_INT\b[^\n]*?)\s+nf=[^\s]+",
                      r"\1 nf=nf", text, count=1)
        if "nf=nf" not in text:
            text = re.sub(r"(\bASMHEMT_INT\b[^\n]*)$", r"\1 nf=nf", text,
                          count=1, flags=re.M)
    if "t" in geo:
        text = re.sub(r"tnom=[^\s]+", f"tnom={geo['t']:g}", text, count=1)
    return text

def _apply_device_to_card(card: str, geo: dict, project: str) -> str:
    """生成 SUBCKT w/l 和 tnom 改好的模型卡（写 VM），返回新路径。

    w/l 是 SUBCKT 实例参数，`set_param` 设不到、`add_devicecopy` 也不认（实测
    都无效）。历史 IV 的做法就是改模型卡文件：cree_006d_final_v4.lib 的 SUBCKT
    写成 w=1.2e-3 l=2.5e-7。这里按数据 device 动态生成等价模型卡。
    """
    import subprocess
    import tempfile
    ssh_key = str(VM_SSH_KEY)
    # ssh 读取模板卡偶发瞬断（实测恢复时一次 cat 失败直接导致 prepare
    # 崩溃）。重试 3 次；仍失败则返回原路径并让上层给出明确错误。
    text = ""
    for _i in range(3):
        r = subprocess.run(
            ["ssh", "-i", ssh_key, "-o", "StrictHostKeyChecking=no", VM_TARGET,
             f"cat {card}"],
            capture_output=True, text=True, timeout=30)
        text = r.stdout or ""
        if text.strip():
            break
        if _i < 2:
            print(f"         ⚠️ 读取模型卡失败（第 {_i + 1}/3 次），重试…")
            time.sleep(1)
    if not text.strip():
        print(f"         ⚠️ 读不到模型卡 {card}，尺寸未应用")
        return card

    # SUBCKT 行：w 写【单指宽】、nf 写数据指数；内部实例 nf=nf。
    # 2026-11-06 实测：MeQLab 生成的仿真网表是
    #   xh ... MYHEMT w=2.000000e-04 l=2.5e-07
    # ——用数据 device 的 w（单指宽）覆盖 SUBCKT 的 w，且不带 nf。旧实现把
    # 总宽写进 w、内部 nf=1，覆盖后总宽只剩单指宽（实测小 6 倍）。
    # 因此必须把 nf 做成 SUBCKT 形参，内部实例引用它。
    text = _rewrite_card_geometry(text, geo)
    if geo.get("nf_data", 1) != 1:
        print(f"         （卡 SUBCKT：w={geo.get('w_finger', geo.get('w')):g}m（单指宽）"
              f" nf={geo.get('nf_data', 1):g}；内部实例 nf=nf）")

    new_path = f"/tmp/MeqlabProjects/{project}/user/model_card_geo.lib"
    remote_dir = f"/tmp/MeqlabProjects/{project}/user"
    subprocess.run(["ssh", "-i", ssh_key, "-o", "StrictHostKeyChecking=no",
                    VM_TARGET, f"mkdir -p {remote_dir}"],
                   capture_output=True, timeout=30)
    local = pathlib.Path(tempfile.gettempdir()) / f"model_card_geo_{project}.lib"
    local.write_text(text, encoding="utf-8")
    sc = subprocess.run(
        ["scp", "-i", ssh_key, "-o", "StrictHostKeyChecking=no",
         str(local), f"{VM_TARGET}:{new_path}"],
        capture_output=True, timeout=30)
    try:
        local.unlink()
    except OSError:
        pass
    if sc.returncode != 0:
        print(f"         ⚠️ 模型卡上传失败：{sc.stderr.strip()[:120]}")
        return card
    return new_path

def _vm_project_exists(project: str) -> bool | None:
    """在 VM 上检查工程目录是否存在：True / False；ssh 不可达返回 None。

    2026-11-06：恢复时 `exist_project` 传了 project_name，而 pmms 要求
    project_path（返回 Input validation error）→ 代码误判「工程不存在」，
    对已有工程又调 generate_project，MeQLab 弹窗
    「Cannot create folder 0 in .../model」，并额外生成 model/1。
    直接看真实工程目录最可靠（~/MeqlabProjects/<project>；/tmp 只是上传暂存）。
    """
    if not re.fullmatch(r"[A-Za-z0-9_.\-]+", str(project or "")):
        return None
    try:
        import subprocess
        r = subprocess.run([
            "ssh", "-i", str(VM_SSH_KEY),
            "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=8",
            VM_TARGET,
            f'test -d "$HOME/MeqlabProjects/{project}" && echo YES || echo NO'],
            capture_output=True, text=True, timeout=20)
        lines = (r.stdout or "").strip().splitlines()
        if not lines:
            return None
        return lines[-1].strip() == "YES"
    except Exception:
        return None

def _vm_file_exists(path: str) -> bool:
    """VM 上某个文件是否存在（ssh test -f，失败返回 False）。"""
    try:
        import subprocess
        r = subprocess.run([
            "ssh", "-i", str(VM_SSH_KEY),
            "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=8",
            VM_TARGET, f"test -f {path} && echo YES || echo NO"],
            capture_output=True, text=True, timeout=20)
        return (r.stdout or "").strip().endswith("YES")
    except Exception:
        return False

async def _generate_project(mcp, project: str) -> str:
    """建工程，兼容不同 pmms 版本的参数名（r37）。

    - 新版 pmms：`project_path`（与 gRPC GenerateProjectRequest 一致）；
    - 部分旧版：`project_name`。
    传错时 pmms 返回 "unexpected keyword argument" 文本（不是建工程失败），
    而 open_project 又会静默成功 → 继续在旧工程上跑，必须显式回退。
    """
    r = await mcp.call("generate_project", {"project_path": project})
    if "错误" in (r or "") and ("project_path" in (r or "")
                               or "unexpected" in (r or "")):
        print("         ⚠️ generate_project 不支持 project_path → 回退 project_name")
        r = await mcp.call("generate_project", {"project_name": project})
    return r

def _geometry_summary(devices) -> list:
    """r61：把 device 字段换成显式几何：单指宽 × nf = 总宽（um）。

    正式数据 device 的 w 是单指宽、nf 是指数（用户确认）；旧数据 w 已是总宽
    （nf=1）时 w_total = w，兼容。写进 data_facts，避免 LLM 把 0.2mm 当总宽。
    """
    out = []
    for d in devices or []:
        if not isinstance(d, dict):
            continue
        item = {}
        w = d.get("w")
        nf = d.get("nf")
        nf = float(nf) if isinstance(nf, (int, float)) and nf > 0 else 1.0
        if isinstance(w, (int, float)):
            item = {"w_per_finger_um": float(w), "nf": nf,
                    "w_total_um": float(w) * nf,
                    "note": "总栅宽 = 单指宽 × nf；模型卡按总宽写、nf=1"}
        elif isinstance(d.get("wr"), (int, float)):
            item = {"w_total_um": float(d["wr"]) * 1e6, "nf": nf,
                    "note": "Primarius wr 已是总宽"}
        if isinstance(d.get("l"), (int, float)):
            item["l_um"] = float(d["l"])
        elif isinstance(d.get("lr"), (int, float)):
            item["l_um"] = float(d["lr"]) * 1e6
        if isinstance(d.get("t"), (int, float)):
            item["t_c"] = float(d["t"])
        if item:
            out.append(item)
    return out

def _to_number(s):
    """能转成数字就转，转不了保留原字符串。"""
    try:
        return float(s)
    except (TypeError, ValueError):
        return s

def _device_fingerprint(data_path: str) -> dict:
    """数据文件的器件指纹（初值文件的跨器件校验用）。

    初值只对「同一个器件、同一组偏置」有意义：换个器件就是另一套几何/掺杂，
    沿用上一轮的参数等于带着答案跑，会污染评测结论。指纹取数据文件名 +
    device 头里的总宽/栅长/温度，任一不符即拒绝加载。
    """
    fp = {"data_file": pathlib.Path(data_path).name if data_path else ""}
    if not data_path or not os.path.exists(data_path):
        return fp
    try:
        for line in open(data_path, encoding="utf-8", errors="ignore"):
            m = re.search(r"device=\(([^)]*)\)", line)
            if not m:
                continue
            dev = {str(k).lower(): v for k, v in _parse_kv(m.group(1)).items()}
            if "t" not in dev and "temp" in dev:
                dev["t"] = dev["temp"]
            for key, tag in (("w", "w_um"), ("l", "l_um"), ("t", "t_c")):
                if isinstance(dev.get(key), (int, float)):
                    fp[tag] = float(dev[key])
            break
    except Exception:
        pass
    return fp

def _parse_kv(text: str) -> dict:
    """解析 pms 头里 (k=v,k=v) 形式。"""
    out = {}
    for part in (text or "").split(","):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        out[k.strip()] = _to_number(v.strip())
    return out

def _parse_p_axis(hdr: str) -> dict:
    """p=Vgs(-10,-9.5,...) → {"var": "Vgs", "values": [...]}。"""
    m = re.search(r"\bp=([A-Za-z_]\w*)\(([^)]*)\)", hdr)
    if not m:
        return {}
    vals = [_to_number(x.strip()) for x in m.group(2).split(",") if x.strip()]
    return {"var": m.group(1), "values": vals, "count": len(vals)}

def _compact_values(vals: list, limit: int = 40) -> list | dict:
    """值太多时压缩成范围摘要；少时原样返回。"""
    if len(vals) <= limit:
        return vals
    nums = [v for v in vals if isinstance(v, (int, float))]
    if len(nums) != len(vals):
        return vals
    return {"count": len(vals), "min": min(nums), "max": max(nums),
            "head": vals[:3], "tail": vals[-3:]}

def _sparam_facts(path: str, facts: dict) -> dict:
    """把 Touchstone 文件的事实整理成与 pms 同构的结构。

    每个 S 参数当成一个「页」，x = freq，y = [Sxx_db]。
    没有 vgs/vds 维度 —— 这是频域数据，提参要靠 cgso/cgdo/… 这类寄生参数。
    """
    curves = load_sparam(path)
    if not curves:
        facts["source_format"] = "s2p"
        facts["error"] = "Touchstone 解析失败或没有有效数据"
        return facts

    freqs = [f for f, _ in next(iter(curves.values()))]
    facts["source_format"] = "s2p"
    for name, pts in curves.items():
        facts["groups"].append({
            "name": name, "kind": "rf", "x": "freq", "y": [f"{name}_db"],
            "n_points": len(pts),
            "x_values": [p[0] for p in pts],
            "x_range": [min(p[0] for p in pts), max(p[0] for p in pts)],
            "sweep": None, "fixed": None, "device": None,
        })

    facts["dimensions"] = {"freq": _compact_values(freqs)}
    facts["pages"] = [{"id": g["name"], "page": g["name"], "kind": "rf", "x": "freq",
                       "sweep": None, "n_points": g["n_points"], "fixed": None}
                      for g in facts["groups"]]
    blocks, total = _vector_layout(facts["groups"])
    facts["vector_blocks"] = blocks
    facts["vector_length"] = total
    facts["n_groups"] = len(facts["groups"])
    return facts

_CV_CATEGORIES = ("cgs", "cgd", "cds", "cgg", "cgc", "cgb", "cj", "cbs")

def _cv_from_category(hdr: str) -> str | None:
    """从 header 的 category 判断这是哪条电容曲线（cgs/cgd/…）；不是电容页返回 None。

    取的是 category 的第一个下划线前缀：cgs_vgs / cgd_vgd / cgg_vgs_vps …
    """
    m = re.search(r"category\s*=\s*([A-Za-z0-9_]+)", hdr or "")
    if not m:
        return None
    head = m.group(1).lower().split("_")[0]
    return head if head in _CV_CATEGORIES else None

def _classify_group(g: dict) -> str:
    """按轴组合识别 group 类型，不硬编码组名（数据命名可能不同）。"""
    name = str(g.get("name") or "").lower()
    x = str(g.get("x") or "").lower()
    sweep = str((g.get("sweep") or {}).get("var") or "").lower()
    fixed = {str(k).lower() for k in (g.get("fixed") or {})}
    ys = [str(y).lower() for y in (g.get("y") or [])]

    # 电容类：y 是 C，或组名含 cv/cgs/cgd/cds
    if "c" in ys or any(t in name for t in ("cv", "cgs", "cgd", "cds", "cgc")):
        return "cv" if x in ("vgs", "vds", "") else "cv"
    # 脉冲类：组名含 pulse
    if "pulse" in name:
        return "pulse_iv" if x in ("vgs", "vds") else "pulse"
    if x == "vds" and sweep in ("vgs", "vbs"):
        return "iv_output"
    if x == "vgs" and "vds" in fixed:
        return "iv_transfer"
    if x in ("freq", "frequency"):
        return "rf"
    if x in ("time", "t"):
        return "transient"
    return "unknown"

def _vector_layout(groups: list) -> tuple[list, int]:
    """向量由哪些块拼成 —— 必须与 vm_vec.py 的输出顺序严格一致。

    按【结构】而不是组名分类，换一份数据（CV / Pulse / RF / 自制）不用改代码：
      ① 第一个多列组（有 sweep 且列数匹配）→ 所有列各一段
      ② 其余所有有数据的组            → 每组一段
    去重只对 Id 类生效（Id-Vg 可能只是 id_vd 的切片）；电容等不参与去重。
    """
    blocks, offset = [], 0
    grid = set()
    handled = set()

    # ① 多列组
    for i, g in enumerate(groups):
        sw = g.get("sweep") or {}
        vals = sw.get("values")
        ncol = int(sw.get("count") or 0)
        npts = int(g.get("n_points") or 0)
        if (not isinstance(vals, list) or ncol <= 1 or len(vals) != ncol
                or npts <= 0):
            continue
        blocks.append({"page": g.get("name"), "kind": "columns",
                       "n_columns": ncol, "n_points": npts,
                       "offset": offset, "length": ncol * npts})
        offset += ncol * npts
        grid = {round(float(x), 6) for x in (g.get("x_values") or [])}
        handled.add(i)
        break

    # ② 其余所有组
    for i, g in enumerate(groups):
        if i in handled:
            continue
        npts = int(g.get("n_points") or 0)
        if npts < 2:
            continue
        yname = ((g.get("y") or [""])[0] or "").lower()
        vds = (g.get("fixed") or {}).get("vds")
        if (yname.startswith("id") and isinstance(vds, (int, float))
                and round(float(vds), 6) in grid):
            continue                      # 与多列组重复的 Id-Vg 切片
        blocks.append({"page": g.get("name"), "kind": "single",
                       "n_points": npts, "offset": offset, "length": npts})
        offset += npts
    return blocks, offset

def read_dataset_facts(path: str) -> dict:
    """从 pms 解析纯事实：组、轴、扫描变量、固定条件、点数、器件事项。

    只回答「文件里有什么」，不做任何判断（不写「单温度」「已剔除」之类），
    缺失字段不猜。解析失败时返回 error，而不是编一个默认值。
    """
    facts = {"source_format": "pms", "file": "", "groups": [],
             "dimensions": {}, "devices": []}
    if not path:
        facts["error"] = "未提供数据路径"
        return facts
    facts["file"] = pathlib.Path(path).name

    # Touchstone 不是 pms 结构，走独立分支，否则下面的 {group=…} 解析器会一无所获
    if str(path).lower().endswith((".s2p", ".s1p")):
        return _sparam_facts(path, facts)

    if not os.path.exists(path):
        facts["error"] = "文件不存在"
        return facts

    pages, hdr, rows = [], None, []
    try:
        for line in open(path, encoding="utf-8", errors="ignore"):
            s = line.strip()
            if s.startswith("{group="):
                if hdr:
                    pages.append((hdr, rows))
                hdr, rows = s, []
            elif re.match(r"^[-\d.eE+]", s):
                parts = s.split()
                if len(parts) >= 2:
                    rows.append([float(x) for x in parts])
        if hdr:
            pages.append((hdr, rows))
    except Exception as e:
        facts["error"] = f"{type(e).__name__}: {e}"
        return facts

    last_main = {}          # 上一个「主头」的属性，供子页继承（如 CV 的 x=Vgs）

    for h, r in pages:
        g = {"n_points": len(r)}
        m = re.search(r"group=([^,]+)", h)
        g["name"] = m.group(1) if m else None
        m = re.search(r"\by=\(([^)]*)\)", h)
        g["y"] = [x.strip() for x in m.group(1).split(",")] if m else []
        m = re.search(r"\bx=([A-Za-z_]\w*)", h)
        g["x"] = m.group(1) if m else None
        pa = _parse_p_axis(h)
        if pa:
            pa["values"] = _compact_values(pa["values"])
            g["sweep"] = pa
        m = re.search(r"condition=\(([^)]*)\)", h)
        if m:
            g["fixed"] = _parse_kv(m.group(1))
        m = re.search(r"device=\(([^)]*)\)", h)
        if m:
            g["device"] = _parse_kv(m.group(1))
        # MeQLab 的页类型（cgs_vgs / ids_vds_vgs / …）。
        # 实测 CV 的 page_string 必须用 category，用 group 名会报
        # "no view group loaded"。
        m = re.search(r"category\s*=\s*([A-Za-z0-9_]+)", h)
        if m:
            g["category"] = m.group(1)

        # 子页（{group=CV_Cgs,vds=10}）不带 x / condition / device ——
        # 从主头继承 x、从裸 kv 里取固定偏置，否则下游认不出它在扫什么。
        if g["x"]:
            last_main = {"x": g["x"], "y": g["y"], "device": g.get("device"),
                         "fixed": dict(g.get("fixed") or {}), "sweep": g.get("sweep")}
        else:
            if last_main.get("x"):
                g["x"] = last_main["x"]
            if not g["y"] and last_main.get("y"):
                g["y"] = last_main["y"]
            if not g.get("device") and last_main.get("device"):
                g["device"] = dict(last_main["device"])
            inherited = dict(last_main.get("fixed") or {})
            # 裸 kv：{group=CV_Cgs,vds=10} 里的 vds=10
            for kv in re.findall(r"[,{]([A-Za-z_]\w*)\s*=\s*(-?[\d.eE+]+)", h):
                try:
                    inherited[kv[0].lower()] = float(kv[1])
                except ValueError:
                    pass
            g["fixed"] = inherited or None

        # 子页常常没有 p= 轴声明，但 x 是已知的 —— 从数据行第一列还原扫描轴
        if not g.get("sweep") and g["x"] and r:
            xs = [row[0] for row in r]
            g["sweep"] = {"var": g["x"], "values": _compact_values(xs)}
        if r:
            xs = [row[0] for row in r]
            g["x_range"] = [min(xs), max(xs)]
            g["x_values"] = xs          # 完整 x 轴，用于判断转移特性是否已在输出特性网格里
        # 扫描变量每一档的峰值 —— 用来区分「扫了」和「真有数据」。
        # 关断区整列都是数值底（1e-20 量级），对特征定义毫无用处。
        # 只有「扫描变量占列、x 占第一行」的结构（如 id_vd：每列一个 Vgs）
        # 才能按列取峰值。CV 是「扫描变量占行、每行 3 个电容」，列数对不上，
        # 硬算会把大部分档位误判成「无数值」。
        if (g.get("sweep") and isinstance(g["sweep"].get("values"), list) and r
                and len(g["sweep"]["values"]) + 1 == len(r[0])):
            peaks = []
            for ci in range(len(g["sweep"]["values"])):
                col = [row[ci + 1] for row in r if len(row) > ci + 1]
                peaks.append(max(abs(v) for v in col) if col else 0.0)
            g["sweep"]["peaks"] = peaks
        g["kind"] = _classify_group(g)
        facts["groups"].append(g)

    # 出现过的所有维度（扫描变量 + 固定条件 + 器件几何），只记录实际值
    dims = {}

    def add_dim(k, v):
        # 统一小写：p=Vbs(0) 与 condition=(vbs=0) 是同一个维度
        lst = dims.setdefault(str(k).lower(), [])
        if v not in lst:
            lst.append(v)

    seen_dev = set()
    for g in facts["groups"]:
        sw = g.get("sweep") or {}
        if sw.get("var"):
            vals = sw.get("values")
            if isinstance(vals, dict):
                add_dim(sw["var"], f"{vals['count']} 点, {vals['min']}..{vals['max']}")
            elif isinstance(vals, list):
                # ⚠️ dimensions 回答的是「我手上有什么数据」，不是「扫过哪里」。
                # 关断区整列是数值底，把它们算进维度会让 LLM 误以为亚阈区有采样。
                # ⚠️ 不要用 continue —— 会跳过下面的 fixed 收集（vds 就丢了）。
                peaks = sw.get("peaks")
                kept = vals
                if peaks and len(peaks) == len(vals):
                    pmax = max(peaks) or 1.0
                    keep = [v for v, pk in zip(vals, peaks) if pk >= pmax * 0.02]
                    if keep:
                        kept = keep
                for v in kept:
                    add_dim(sw["var"], v)
        # x 轴也是实际数据（CV 的 Vgs 不在 p= 里，只出现在数据行第一列）
        if g.get("x") and isinstance(g.get("x_values"), list):
            for v in g["x_values"]:
                add_dim(g["x"], v)
        for k, v in (g.get("fixed") or {}).items():
            add_dim(k, v)
        for k, v in (g.get("device") or {}).items():
            add_dim(k, v)
        d = g.get("device")
        if d:
            key = json.dumps(d, sort_keys=True, default=str)
            if key not in seen_dev:
                seen_dev.add(key)
                facts["devices"].append(d)

    facts["dimensions"] = dims
    facts["geometry"] = _geometry_summary(facts.get("devices") or [])
    facts["n_groups"] = len(facts["groups"])

    # 页清单：下游测哪些页由它决定，不再写死 4 页
    pages = []
    for g in facts["groups"]:
        if not g.get("n_points"):
            continue                      # 只有声明、没有数据行的主头
        vds = (g.get("fixed") or {}).get("vds")
        pid = g.get("name")
        if (g.get("kind") in ("iv_transfer", "cv", "pulse_iv")
                and isinstance(vds, (int, float))):
            pid = f"{pid}@vds={vds:g}"
        # MeQLab 的 page_string：CV 要去掉我们自己加的 CV_ 前缀
        # （实测 "Cgs@vds=10" 可用；"CV_Cgs@vds=10" 不行）
        # MeQLab 的 page_string（实测）：
        #   * IV 转移特性：group 名带偏置，如 "Id_Vg@vds=10"
        #   * CV：**category@页级条件**，如 "cgs_vgs@vds=30"
        #     - 只写 "cgs_vgs" 一次最多返回前 4 个 vds（MCP 上限），30/35/40 漏测
        #     - 写 group 名（cgs_vds10）会报 "no view group loaded"
        _page = pid
        if g.get("kind") == "cv" and g.get("category"):
            _vds = (g.get("fixed") or {}).get("vds")
            _page = (f"{g['category']}@vds={_vds:g}"
                     if isinstance(_vds, (int, float)) else g["category"])
        pages.append({"id": pid, "page": _page, "kind": g.get("kind"), "x": g.get("x"),
                      "sweep": (g.get("sweep") or {}).get("var"),
                      "n_points": g.get("n_points"), "fixed": g.get("fixed")})
    facts["pages"] = pages

    blocks, total = _vector_layout(facts["groups"])
    facts["vector_blocks"] = blocks
    facts["vector_length"] = total

    if not facts["groups"]:
        facts["error"] = "未解析到任何 {group=...} 块（格式不支持或文件为空）"
    return facts

def _pulse_page_and_grid(path: str) -> tuple[str | None, float, float]:
    """从 pulse pms 解析 page_string 与时间网格（r39）。

    头形如 `{group=pulse_wave,y=(Id,Vg,Vd),x=Time,condition=(tstart=0,tstop=2e-05,tstep=1e-07),...}`
    → page = `Id,Vg,Vd_Time`（MeQLab mediate 页名口径）。
    """
    try:
        txt = pathlib.Path(path).read_text(errors="ignore")
    except Exception:
        return None, 2e-5, 1e-7
    m = re.search(r"\{group=([^,}]+)[^}]*y=\(([^)]+)\),x=([^,}]+)", txt)
    page = None
    if m:
        page = f"{m.group(2)},{m.group(3)}"   # y 列表 + _x
    tstop = float((re.search(r"tstop=([-+0-9.eE]+)", txt) or [0, "2e-5"])[1])
    tstep = float((re.search(r"tstep=([-+0-9.eE]+)", txt) or [0, "1e-7"])[1])
    return page, tstop, tstep

async def _pulse_setup(mcp, ctx, src: str, path: str) -> bool:
    """为 pulse 数据源配置 set_mediate（r39）。

    Pulse 页必须 mediate 才能仿真；模板需 `pei_gen_output=1 spice_output=1`
    且 result 用 `.printtr0`（docs/piv-link-2026-11-05.md 实测）。
    返回是否配置成功（旧版 pmms 无 set_mediate → False，不阻塞其他域）。
    """
    import subprocess
    import tempfile
    page, tstop, tstep = _pulse_page_and_grid(path)
    if not page:
        return False
    txt = pathlib.Path(path).read_text(errors="ignore")
    dm = re.search(r"device=\([^)]*?w=([-+0-9.eE]+)[^)]*?l=([-+0-9.eE]+)", txt)
    w_um = float(dm.group(1)) if dm else 200.0
    l_um = float(dm.group(2)) if dm else 0.25
    # r145：激励按数据波形生成；解析失败才回退到旧 demo PULSE。
    _wave = _pulse_wave_pwl(txt)
    if _wave:
        _vg_expr, _vd_expr = _wave
        if not _quiet_mode():
            print(f"         pulse 激励（数据 PWL）：Vg={_vg_expr[:70]}；Vd={_vd_expr[:70]}")
    else:
        _vd_expr = "PULSE(0.1 20 2u 1n 1n 10u 20u)"
        _vg_expr = "PULSE(-3 0 0.1u 1n 1n 10u 20u)"
        if not _quiet_mode():
            print("         pulse 激励：未解析到 vdq/vgq，回退 demo PULSE")
    netlist = f"""simulator lang=spice
#model#
.option ingold=2
.options pei_gen_output=1 spice_output=1
.temp 25
xh d g 0 0 dt MYHEMT w={w_um*1e-6:.6e} l={l_um*1e-6:.6e}
VD d 0 {_vd_expr}
VG g 0 {_vg_expr}
vdt dt 0 dc=0
.tran #tstep# #tstop#
.print tran v(g) v(d) i(VD)
.end
"""
    remote = f"/tmp/MeqlabProjects/{ctx['project']}/user/pulse_netlist.sp"
    local = pathlib.Path(tempfile.gettempdir()) / f"pulse_{ctx['project']}.sp"
    local.write_text(netlist, encoding="utf-8")
    subprocess.run(["scp", "-i", str(VM_SSH_KEY), "-o", "StrictHostKeyChecking=no",
                    str(local), f"{VM_TARGET}:{remote}"],
                   capture_output=True, timeout=60)
    # r43：set_mediate 的实际 schema 是 simulators 数组（每仿真器一组配置），
    # 不是顶层 simulator/template 字段；read 也是对象（不是 JSON 字符串）。
    payload = {
        "target_type": "page",
        "simulators": [{
            "simulator": "nano", "template": remote, "spname": "pulse.sp",
            "result": "output.output/${base}.printtr0",
            "read": {"mode": "rc", "start_key": "x", "skip_line": 1,
                     "column_number": 4,
                     "entries": [{"name": "Id", "value": "c3"},
                                 {"name": "Vg", "value": "c1"},
                                 {"name": "Vd", "value": "c2"}]}}]}
    # r55：pms 的 y 列名（如 vdq/vgq）不一定等于 MeQLab 的页名。
    # 依次尝试：原样 / 列名映射 / 标准名 / 带组名前缀 / list_pages 实际页名。
    cands = []

    def _add_cand(x):
        x = (x or "").strip()
        if x and x not in cands:
            cands.append(x)

    _add_cand(page)
    _ym = re.search(r"\by=\(([^)]*)\)", txt)
    _names = [x.strip() for x in _ym.group(1).split(",")] if _ym else []
    _alias = {"vdq": "Vd", "vgq": "Vg", "idq": "Id"}
    _mapped = [_alias.get(n.lower(), n) for n in _names]
    if _mapped:
        _add_cand(",".join(_mapped) + ",Time")
    _add_cand("Id,Vg,Vd,Time")
    _add_cand("Id,Vd,Vg,Time")
    for _base in list(cands):
        _add_cand(f"(pulse_wave){_base}")
    try:
        _lp = await mcp.call("list_pages", {})
        for _line in (_lp or "").splitlines():
            if "Time" in _line or "pulse" in _line.lower():
                for _tok in re.findall(r"\([^)]*pulse[^)]*\)[^\s]+|[^\s]+_Time", _line, re.I):
                    _add_cand(_tok)
    except Exception:
        pass

    ok = False
    for _cand in cands:
        payload["target_name"] = _cand
        r = await mcp.call("set_mediate", payload)
        ok = "错误" not in (r or "") and "unexpected" not in (r or "").lower()
        if not _quiet_mode():
            print(f"         pulse mediate（{_cand}）："
                  f"{'成功' if ok else (r or '')[:100]}")
        if ok:
            break
    return ok

def _pulse_parse_printtr0(text: str) -> list[tuple]:
    """解析 Nano .printtr0 → [(time, v(g), v(d), i(VD))]。"""
    rows = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s[0].isalpha() or s[0] in "#%":
            continue
        parts = re.split(r"[\s,]+", s)
        if len(parts) < 4:
            continue
        try:
            rows.append(tuple(float(x) for x in parts[:4]))
        except ValueError:
            pass
    return rows

def _pulse_errors(ctx, src: str, path: str) -> dict:
    """自算 Pulse 页误差：模型 .printtr0 vs 数据 pms（Vg/Vd/Id）。

    MeQLab 的 pulse 视图误差为 NA（docs/piv-link），必须导出后 Python 对比。
    返回 {per: {page: err}, agg}；失败返回 {}。
    """
    import subprocess
    import tempfile
    page, _, _ = _pulse_page_and_grid(path)
    try:
        r = subprocess.run([
            "ssh", "-i", str(VM_SSH_KEY), "-o", "StrictHostKeyChecking=no",
            VM_TARGET,
            "ls -t /home/*/.jms-meqlab/output*.output/*.printtr0 2>/dev/null | head -1"],
            capture_output=True, text=True, timeout=30)
        remote = (r.stdout or "").strip().splitlines()
        if not remote:
            return {}
        local = pathlib.Path(tempfile.gettempdir()) / f"pulse_model_{ctx['project']}.printtr0"
        subprocess.run(["scp", "-i", str(VM_SSH_KEY), "-o", "StrictHostKeyChecking=no",
                        f"{VM_TARGET}:{remote[0]}", str(local)],
                       capture_output=True, timeout=60)
        model = _pulse_parse_printtr0(local.read_text(errors="ignore"))
    except Exception:
        return {}
    # 数据行：time + y 列表（顺序从 pms 头 `y=(...)` 解析，可能是 Id,Vg,Vd 等）
    txt = pathlib.Path(path).read_text(errors="ignore")
    ym = re.search(r"y=\(([^)]+)\)", txt)
    ynames = [x.strip() for x in ym.group(1).split(",")] if ym else ["Id", "Vg", "Vd"]
    data = []
    for line in txt.splitlines():
        s = line.strip()
        if not s or s.startswith(("{", "//")):
            continue
        parts = re.split(r"[\s,]+", s)
        if len(parts) >= 1 + len(ynames):
            try:
                data.append(tuple(float(x) for x in parts[:1 + len(ynames)]))
            except ValueError:
                pass
    if not model or not data:
        return {}
    # 模型 .print 列序固定：time, v(g), v(d), i(VD)
    # 数据 y 名 → 数据列索引；模型列：Id←3（i(VD)=−Id），Vg←1，Vd←2。
    # Primarius 数据的列名可能是 vdq/vgq（拟静态电压），按别名归一。
    _mcol = {"id": 3, "vg": 1, "vd": 2, "idq": 3, "vgq": 1, "vdq": 2}
    _alias = {"idq": "id", "vgq": "vg", "vdq": "vd"}
    m_t = [m[0] for m in model]

    def interp(t, col):
        if t <= m_t[0]:
            return model[0][col]
        for i in range(1, len(model)):
            if m_t[i] >= t:
                t0, t1 = m_t[i - 1], m_t[i]
                v0, v1 = model[i - 1][col], model[i][col]
                return v0 + (v1 - v0) * ((t - t0) / (t1 - t0) if t1 > t0 else 0)
        return model[-1][col]
    errs = {}
    for di, name in enumerate(ynames, start=1):
        _key = _alias.get(name.lower(), name.lower())
        if _key not in _mcol:
            continue
        sign = -1.0 if _key == "id" else 1.0
        res, mx = [], 1e-30
        for row in data:
            t, d = row[0], row[di]
            m = sign * interp(t, _mcol[_key])
            res.append(m - d)
            mx = max(mx, abs(d))
        if mx > 1e-30 and res:
            errs[name] = math.sqrt(sum(x * x for x in res) / len(res)) / mx
    # r190：Pulse 评分只看电流列（Id/idq）。Vg/Vd 是激励电压，模型侧由同一
    # 激励驱动、几乎逐点相等，把它们平均进误差会稀释真实的 Id 波形偏差。
    _id_keys = {k for k in errs
                if _alias.get(str(k).lower(), str(k).lower()) == "id"}
    if _id_keys:
        errs = {k: errs[k] for k in _id_keys}
    if not errs:
        return {}
    page_key = page or "pulse_wave"
    agg = sum(errs.values()) / len(errs)
    print(f"         pulse 误差口径：只统计电流列 {sorted(errs)}"
          f"（Vg/Vd 为激励，不计分）")
    return {"per": {f"{src}:{page_key}": round(agg, 4)}, "agg": round(agg, 4)}

def _sp_page_specs(data_path: str) -> list[dict]:
    """S 参数 pms → 每个偏置页的 page_string（r28）。

    MeQLab 的 S 页 page_string 形式（实测）：<y列表>_<x>@<条件;条件>
    例如 s11r,s11i,s12r,s12i,s21r,s21i,s22r,s22i_freq@vgs=-0.5;vds=10.0
    空页一次只能拿 4 组；用该形式可以按偏置分批覆盖全部页。
    """
    out = []
    try:
        for line in open(data_path, encoding="utf-8", errors="ignore"):
            s = line.strip()
            if not s.startswith("{group=spar"):
                continue
            my = re.search(r"y=\(([^)]*)\)", s)
            mx = re.search(r"x=(\w+)", s)
            mc = re.search(r"condition=\(([^)]*)\)", s)
            if not (my and mx and mc):
                continue
            cond = [p.strip() for p in mc.group(1).split(",") if "=" in p]
            kv = dict(p.split("=", 1) for p in cond)
            if "vgs" not in kv or "vds" not in kv:
                continue
            page = f"{my.group(1)}_{mx.group(1)}@" + ";".join(cond)
            out.append({"page": page, "vgs": kv["vgs"], "vds": kv["vds"]})
    except Exception:
        pass
    return out

def merge_profiles(primary: dict, primary_source: str, extras: list) -> dict:
    """合并多数据源画像：每页带 source 字段，view_pages 据此分批。

    extras: [(source_name, facts)]。
    为什么必须多源：同一 pms 混 IV 与 C，load_data 报「成功」但数据源不注册
    （2026-11-03 实测，list_data_sources 为空）；同工程多数据源可行。
    """
    pairs = [(primary_source, primary or {})] + list(extras or [])
    out = dict(primary or {})
    pages = []
    for src, facts in pairs:
        for p in (facts or {}).get("pages") or []:
            q = dict(p)
            q["source"] = src
            pages.append(q)
    out["pages"] = pages
    out["sources"] = [s for s, _ in pairs]
    # groups 也要合并：_families_from_facts 靠 kind 判数据域（IV+CV 联调要同时
    # 返回 dc_iv 与 cv，否则 CV 的耦合组合会在组合步被过滤掉）。
    groups = []
    for src, facts in pairs:
        for g in (facts or {}).get("groups") or []:
            q = dict(g)
            q["source"] = src
            groups.append(q)
    out["groups"] = groups
    out["n_groups"] = len(groups)
    dims = {}
    for _src, facts in pairs:
        for k, vs in ((facts or {}).get("dimensions") or {}).items():
            lst = dims.setdefault(k, [])
            for v in vs:
                if v not in lst:
                    lst.append(v)
    out["dimensions"] = dims
    # r61：合并几何摘要（显式单指宽 × nf = 总宽），去重保留来源。
    geoms, seen_g = [], set()
    for src, facts in pairs:
        for g in (facts or {}).get("geometry") or []:
            q = dict(g)
            q["source"] = src
            key = json.dumps(q, sort_keys=True, default=str)
            if key not in seen_g:
                seen_g.add(key)
                geoms.append(q)
    out["geometry"] = geoms
    return out

def _merged_profile(ctx: dict) -> dict:
    """主源 + 额外源画像（含 extra_sources[].exclude_pages 页级排除）。

    audit 与 plan 共用同一份口径：plan 若只读主源，LLM 看不到 CV 页，
    stage_order 不会为 CV 参数留阶段。
    """
    prof = read_dataset_facts(ctx.get("data_path") or "")
    extras = []
    for n, p in (ctx.get("extra_paths") or {}).items():
        f = read_dataset_facts(p)
        ex = (ctx.get("extra_excludes") or {}).get(n) or []
        if ex:
            # 页级排除（如 MeQLab 的 Cds 视图模型值异常，误差 2000%+ 会吞掉
            # 其他所有页的权重）。按页名前缀匹配，配置写在 extra_sources 里。
            f = {**f,
                 "pages": [pg for pg in (f.get("pages") or [])
                           if not any(str(pg.get("page") or "").startswith(x)
                                      for x in ex)],
                 "groups": [g for g in (f.get("groups") or [])
                            if not any(str(g.get("name") or "").startswith(x)
                                       for x in ex)]}
        extras.append((n, f))
    if extras:
        prof = merge_profiles(prof, ctx.get("source") or "data", extras)
    return prof

def curve_page_map(path: str) -> dict:
    """r57：从 pms 的 group 头生成 {曲线键: 数据组名}，作为页映射的数据来源。

    键的展开规则与 `load_curves` 保持一致（Primarius 原始组名 + 旧合成组名 +
    CV + pulse）。页名直接取数据里的 group 名，不再写死旧页名字符串。
    S 参数（spar）不在此表内，由 `_spar_pages` 单独处理。
    """
    pages, hdr, rows = [], None, []
    try:
        for line in open(path, encoding="utf-8", errors="ignore"):
            s = line.strip()
            if s.startswith("{group="):
                if hdr:
                    pages.append((hdr, rows))
                hdr, rows = s, []
            elif re.match(r"^[-\d.eE+]", s):
                p = s.split()
                if len(p) >= 2:
                    rows.append([float(x) for x in p])
        if hdr:
            pages.append((hdr, rows))
    except Exception:
        return {}
    out = {}

    def _nums(s):
        try:
            return [float(x) for x in s.split(",") if str(x).strip()]
        except ValueError:
            return []

    for h, r in pages:
        if not r:
            continue
        gm = re.search(r"group=([^,}]+)", h)
        gname = gm.group(1).strip() if gm else "?"
        xm = re.search(r"\bx=([A-Za-z_]\w*)", h)
        xv = (xm.group(1).lower() if xm else "")
        pm = re.search(r"p=Vgs\(([^)]*)\)", h)
        pd = re.search(r"p=Vds\(([^)]*)\)", h)
        yl = re.search(r"\by=\(([^)]*)\)", h)
        yn = [x.strip() for x in yl.group(1).split(",")] if yl else []
        # Primarius 原始组名
        if "MOS_Id" in h and xv == "vds" and pm and yn and yn[0] == "Id":
            for vg in _nums(pm.group(1)):
                out[f"id_vd@vgs={vg:g}"] = gname
            continue
        if "MOS_Id" in h and xv == "vgs" and pd and yn and yn[0] == "Id":
            for vd in _nums(pd.group(1)):
                out[f"Id@vds={vd:g}"] = gname
            continue
        if "Ig_Vg" in h and pd and yn and yn[0] == "Ig":
            for vd in _nums(pd.group(1)):
                out[f"Ig@vds={vd:g}"] = gname
            continue
        cvn = next((c for c in ("Cgs", "Cgd", "Cds")
                    if re.search(rf"group={c}\b", h)), None)
        if cvn and xv == "vds" and pm:
            for vg in _nums(pm.group(1)):
                out[f"{cvn}@vgs={vg:g}"] = gname
            continue
        # 旧合成组名
        if "id_vd" in h:
            m = re.search(r"p=Vgs\(([^)]*)\)", h)
            for vg in (_nums(m.group(1)) if m else []):
                out[f"id_vd@vgs={vg:g}"] = gname
        elif "Id_Vg" in h:
            m = re.search(r"vds=([-\d.]+)", h)
            if m:
                vd = float(m.group(1))
                # 保留偏置：每个 Vds 是独立页。只写 gname 会把所有 Vds 合并成
                # 一页，fit check 重算后 `per_page` 只剩 `Id_Vg`，页级门 0.12
                # 永远拿不到最差页（2026-11-08 实测 gate 在 0.0808 提前切域）。
                out[f"Id@vds={vd:g}"] = f"{gname}@vds={vd:g}"
        elif cvn and xv != "vds":
            m = re.search(r"vds=([\d.]+)", h)
            if m:
                vd = float(m.group(1))
                # 与 _page_of_curve 的 CV 页键一致（cgs_vds10）。
                out[f"{cvn}@vds={vd:g}"] = f"{cvn.lower()}_vds{vd:g}"
        elif "pulse" in h.lower():
            out["pulse_iv"] = gname
    return out

def _sp_norm_cond(key: str) -> str:
    """归一化 S 页条件：vgs=-0.5,vds=10.0 / vgs=-0.5|vds=10.0 → vgs=-0.5;vds=10.0。"""
    s = str(key or "")
    parts = re.findall(r"(vgs|vds|vbs)\s*=\s*([-+0-9.eE]+)", s, re.I)
    if not parts:
        return s.strip()
    return ";".join(f"{k.lower()}={float(v):g}" for k, v in parts)

def _spar_pages_text(txt: str) -> dict:
    """_spar_pages 的文本版本（check 里直接解析 ssh 读回的 .dat 内容）。"""
    import re as _re
    pages = {}
    cur = None
    for line in (txt or "").splitlines():
        s = line.strip()
        if not s or s.startswith(("//", "#", "!")):
            continue
        if s.startswith("{group="):
            m = _re.search(r"condition=\(([^)]*)\)", s)
            cur = pages.setdefault(_sp_norm_cond(m.group(1) if m else "default"), [])
            continue
        if s.startswith("[IN("):
            m = _re.search(r"IN\(([^)]*)\)", s)
            cur = pages.setdefault(_sp_norm_cond(m.group(1) if m else "default"), [])
            continue
        if cur is None:
            continue
        parts = _re.split(r"[\s,]+", s)
        if len(parts) < 9:
            continue
        try:
            v = [float(x) for x in parts[:9]]
        except ValueError:
            continue
        f = v[0]
        if f > 1e6:
            f = f / 1e9
        cur.append((f, complex(v[1], v[2]), complex(v[3], v[4]),
                    complex(v[5], v[6]), complex(v[7], v[8])))
    return {k: v for k, v in pages.items() if len(v) >= 2}

def _spar_pages(path: str) -> dict:
    """解析 S 数据（pms 的 spar 组或 save_sim_result 的 ECD .dat）。

    返回 {归一化条件: [(freq_hz, s11, s12, s21, s22), ...]}（复数）。
    pms 头：{group=spar...,y=(s11r,s11i,...),x=freq,condition=(vgs=..,vds=..)}
    数据行：freq  s11r s11i s12r s12i s21r s21i s22r s22i
    ECD .dat：{group} 头 + [IN(vgs=..|vds=..),OUT(),REF()] + 逗号分隔数据行。
    """
    import cmath
    pages: dict[str, list] = {}
    cur = None
    try:
        txt = pathlib.Path(path).read_text(errors="ignore")
    except Exception:
        return {}
    for line in txt.splitlines():
        s = line.strip()
        if not s or s.startswith(("//", "#", "!")):
            continue
        if s.startswith("{group="):
            m = re.search(r"condition=\(([^)]*)\)", s)
            cur = pages.setdefault(_sp_norm_cond(m.group(1) if m else "default"), [])
            continue
        if s.startswith("[IN("):
            m = re.search(r"IN\(([^)]*)\)", s)
            cur = pages.setdefault(_sp_norm_cond(m.group(1) if m else "default"), [])
            continue
        if cur is None:
            continue
        parts = re.split(r"[\s,]+", s)
        if len(parts) < 9:
            continue
        try:
            v = [float(x) for x in parts[:9]]
        except ValueError:
            continue
        f = v[0]
        if f > 1e6:          # .dat 可能带 Hz 单位；pms 用 GHz
            f = f / 1e9
        cur.append((f,
                    complex(v[1], v[2]), complex(v[3], v[4]),
                    complex(v[5], v[6]), complex(v[7], v[8])))
    return {k: v for k, v in pages.items() if len(v) >= 2}

def _sp_metrics(rows) -> dict:
    """S(f) → 低频 Cgd/Cgs、5GHz Cgd/Cgs、h21、MAG、Ft、Fmax。

    Z0=50：
      Y = (1/Z0)(I−S)(I+S)^−1
      Cgd = −Im(Y12)/ω；Cgs = Im(Y22+Y12)/ω
      h21 = −2S21 / [(1−S11)(1−S22) − S12S21]
      MAG = |S21/S12|；k = (1−|S11|²−|S22|²+|Δ|²)/(2|S12S21|)
      Ft = |h21|=1 的频率；Fmax = MAG=1 的频率（仅 k>1）
    """
    import cmath
    import math
    if not rows:
        return {}
    z0 = 50.0

    def s2y(s11, s12, s21, s22):
        # I + S 与 I − S（2×2 复数）
        a = 1 + s11; b = s12; c = s21; d = 1 + s22
        det = a * d - b * c
        if abs(det) < 1e-30:
            return None
        inv = ((d / det, -b / det), (-c / det, a / det))
        ims = ((1 - s11), -s12), (-s21, (1 - s22))
        y = [[(ims[i][0] * inv[0][j] + ims[i][1] * inv[1][j]) / z0
              for j in range(2)] for i in range(2)]
        return y

    def interp_cross(fs, vals, target=1.0):
        for i in range(1, len(fs)):
            v0, v1 = vals[i - 1], vals[i]
            if (v0 - target) * (v1 - target) <= 0 and v0 != v1:
                return fs[i - 1] + (fs[i] - fs[i - 1]) * ((target - v0) / (v1 - v0))
        return None

    f_lo = rows[0][0]
    y_lo = s2y(*rows[0][1:])
    if not y_lo:
        return {}
    w_lo = 2 * math.pi * max(f_lo * 1e9, 1e6)
    cgd_lo = -y_lo[0][1].imag / w_lo

    def pick_cgs(y, cgd, w):
        """Cgs 组合按端口顺序取正电容：端口2=g 或端口1=g（数据头 port 可能与实际相反）。"""
        a = (y[1][1] + y[0][1]).imag / w      # 端口2 = g
        b = (y[0][0] + y[0][1]).imag / w      # 端口1 = g
        cand = [x for x in (a, b) if x > 0 and (cgd is None or cgd <= 0 or x > cgd)]
        return max(cand) if cand else (a if abs(a) >= abs(b) else b)

    cgs_lo = pick_cgs(y_lo, cgd_lo, w_lo)
    # 5 GHz（取最近点）
    r5 = min(rows, key=lambda r: abs(r[0] - 5.0))
    y5 = s2y(*r5[1:])
    cgd_5 = cgs_5 = None
    if y5:
        w5 = 2 * math.pi * 5e9
        cgd_5 = -y5[0][1].imag / w5
        cgs_5 = pick_cgs(y5, cgd_5, w5)
    fs, h21, mags = [], [], []
    for f, s11, s12, s21, s22 in rows:
        fs.append(f)
        h21.append(abs(-2 * s21 / ((1 - s11) * (1 - s22) - s12 * s21))
                   if abs((1 - s11) * (1 - s22) - s12 * s21) > 1e-30 else 0.0)
        mags.append(abs(s21 / s12) if abs(s12) > 1e-30 else 0.0)
    ft = interp_cross(fs, h21, 1.0)
    # 稳定因子 k：取全频段最大值（单点可能恰在边界）
    k_vals = []
    for f, s11, s12, s21, s22 in rows:
        delta = s11 * s22 - s12 * s21
        denom = 2 * abs(s12 * s21)
        if denom > 1e-30:
            k_vals.append((1 - abs(s11) ** 2 - abs(s22) ** 2
                           + abs(delta) ** 2) / denom)
    k_max = max(k_vals) if k_vals else None
    _k_ok = (k_max is None or k_max > 1)   # 稳定因子 k>1 才用 MAG
    fmax = interp_cross(fs, mags, 1.0) if _k_ok else None
    # 未穿过 1 且最后 MAG 明显下降：按高频 log 斜率外推（-20dB/dec 近似）；
    # 斜率接近 0（MAG 平坦）或外推 >10 THz 视为不可信，返回 None。
    if _k_ok and fmax is None and mags and mags[-1] > 1 and len(fs) >= 2:
        f1, f2 = fs[-2], fs[-1]
        m1 = math.log10(max(mags[-2], 1e-30))
        m2 = math.log10(max(mags[-1], 1e-30))
        if f2 > f1 and m2 != m1:
            slope = (m2 - m1) / (math.log10(f2) - math.log10(f1))
            if slope < -1e-3:
                try:
                    _fm = f2 * 10 ** ((0 - m2) / slope)
                    fmax = _fm if _fm < 1e4 else None
                except OverflowError:
                    fmax = None
    return {"cgd_lf": cgd_lo, "cgs_lf": cgs_lo,
            "cgd_5g": cgd_5, "cgs_5g": cgs_5,
            "ft_ghz": ft, "fmax_ghz": fmax, "k_max": k_max}

def load_sparam(path: str) -> dict:
    """解析 Touchstone .s2p → {"S11@f": [(GHz, mag_db), ...], ...}。

    两端口文件里每行是 freq  S11 S21 S12 S22（格式由 `#` 行声明）。
    这里统一转成 dB 幅度，便于和 .MEASURE 风格的 max/min/avg 一起用。
    """
    import math
    curves = {"S11": [], "S21": [], "S12": [], "S22": []}
    fmt, scale, z0 = "MA", "HZ", 50.0
    try:
        for line in open(path, encoding="utf-8", errors="ignore"):
            t = line.strip()
            if not t or t.startswith("!"):
                continue
            if t.startswith("#"):
                up = t.upper()
                fmt = "DB" if "DB" in up else ("MA" if "MA" in up else "RI")
                scale = "GHZ" if "GHZ" in up else ("MHZ" if "MHZ" in up else "HZ")
                m = re.search(r"R\s+([\d.]+)", up)
                if m:
                    z0 = float(m.group(1))
                continue
            parts = t.split()
            if len(parts) < 9:
                continue
            v = [float(x) for x in parts[:9]]
            f = v[0] * (1e-3 if scale == "MHZ" else 1.0)
            for k, idx in enumerate((1, 3, 5, 7)):
                a, b = v[idx], v[idx + 1]
                if fmt == "DB":
                    mag_db = a
                elif fmt == "MA":
                    mag_db = 20 * math.log10(max(a, 1e-30))
                else:                                    # RI
                    mag_db = 20 * math.log10(max(math.hypot(a, b), 1e-30))
                curves[["S11", "S21", "S12", "S22"][k]].append((f, mag_db))
    except Exception:
        return {}
    return {k: v for k, v in curves.items() if len(v) >= 2}

def prior_text(facts: dict) -> str:
    """按数据实际包含的维度裁剪先验知识。

    没有脉冲/瞬态数据时去掉「陷阱引起的回落」一节——否则 LLM 容易把
    高场回落误归因为陷阱，而数据里根本没有证据支撑这个判断。
    """
    path = _MOD_DIR / "knowledge" / "gan_curve_prior.md"
    try:
        text = path.read_text(encoding="utf-8")
    except Exception:
        return "（无先验知识文件）"
    groups = facts.get("groups") or []
    has_pulse = any(
        str(g.get("x") or "").lower() in {"time", "t"}
        or "pulse" in str(g.get("name") or "").lower()
        for g in groups
    )
    if not has_pulse:
        text = re.sub(r"\n## 2\. 陷阱引起的回落.*?(?=\n## )", "\n", text, flags=re.S)
    return text[:4000]

def _load_plan_snapshot(ctx: dict) -> dict | None:
    """读取上次成功写入的 plan 快照（特征/阶段表/开关）。

    用在两种情形：① LLM plan 失败回退默认表；② 断点恢复但 state 无 plan。
    没有 plan 就没有特征定义，decide 与前端都拿不到特征值。
    """
    try:
        p = (_ROOT_DIR
             / "checkpoints" / f"_plan_{ctx.get('project')}.json")
        d = json.loads(p.read_text(encoding="utf-8"))
        pl = d.get("plan") or {}
        return pl if pl.get("features") else None
    except Exception:
        return None

_BACKUP_KEEP = 10      # 保留最近 N 份

_BACKUP_EVERY = 10     # 每 10 轮额外备份一次

_LAST_BACKUP: dict = {}  # project → (scan_domains, loop//N)

def _dump_live(state: dict, ctx: dict) -> None:
    """把当前状态写到 checkpoints/_live_<project>.json，供 WebUI 实时读取。

    正式快照（agent_*_params.json）只在 save 节点写一次，所以整轮运行期间
    WebUI 的状态栏永远显示上一轮的旧值。这里每轮 check 后刷新一份轻量快照。
    失败不影响主流程。
    """
    try:
        proj = ctx.get("project") or "unknown"
        d = {
            "project": proj,
            "stage": state.get("stage"),
            "loop": state.get("loop_count"),
            "err": state.get("err"),
            "best_err": state.get("best_err"),
            "per_page": state.get("per_page"),
            # 官方口径与新细项（WebUI 状态栏读取）
            "qa_rmse_normalized": state.get("qa_rmse_normalized"),
            "log_per_page": state.get("log_per_page"),
            "deriv_per_page": state.get("deriv_per_page"),
            "shape": state.get("shape"),
            "feature_values": state.get("feature_values"),
            "feature_baseline": state.get("feature_baseline"),
            "curve_coverage": state.get("curve_coverage"),
            "switches": state.get("switches"),
            "selected_params": state.get("selected_params"),
            "next_action": state.get("next_action"),
            "qa_pass": state.get("qa_pass"),
            "params": state.get("params"),
            "ts": time.strftime("%H:%M:%S"),
            "_live": True,
        }
        p = (_ROOT_DIR
             / "checkpoints" / f"_live_{proj}.json")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        _j("check", stage=d.get("stage"), loop=d.get("loop"),
           err=d.get("err"), best=d.get("best_err"),
           per_page=d.get("per_page"))
        # 完整 state 落盘（可选）：供 AGENTIC_GAN_RESUME_STATE 恢复。
        # 只存可 JSON 序列化的字段；失败不影响主流程。
        try:
            safe = {}
            for k, v in (state or {}).items():
                if str(k).startswith("_"):
                    continue
                try:
                    json.dumps(v)
                    safe[k] = v
                except Exception:
                    pass
            # 记录本断点的阶段表签名：恢复时只有签名一致/可识别才做索引迁移，
            # 避免把新表索引当旧表索引搬到错误的组（详见 _remap_stage_indices）。
            try:
                safe["stage_table_sig"] = _stage_table_sig(
                    effective_stages(state))
            except Exception:
                pass
            (p.parent / f"_state_{proj}.json").write_text(
                json.dumps(safe, ensure_ascii=False), encoding="utf-8")
            # 关键节点滚动备份——scan 新增域、或每 _BACKUP_EVERY 轮。
            # 放在写主断点之后，备份内容与主断点一致；失败不影响主流程。
            _key = (tuple(sorted(state.get("scan_domains") or [])),
                    int(state.get("loop_count") or 0) // _BACKUP_EVERY)
            if _LAST_BACKUP.get(proj) != _key:
                _LAST_BACKUP[proj] = _key
                _ts = time.strftime("%Y%m%d_%H%M%S")
                # 加 loop 后缀：同一秒内多次触发（测试/快速重规划）也不会互相覆盖
                _bk = (p.parent /
                       f"_ckpt_{proj}.{_ts}_l{int(state.get('loop_count') or 0)}.json")
                _bk.write_text(json.dumps(safe, ensure_ascii=False),
                               encoding="utf-8")
                _bks = sorted(p.parent.glob(f"_ckpt_{proj}.*.json"),
                              key=lambda x: x.stat().st_mtime, reverse=True)
                for _old in _bks[_BACKUP_KEEP:]:
                    try:
                        _old.unlink()
                    except Exception:
                        pass
                print(f"[ckpt  ] 滚动备份 {_bk.name}"
                      f"（scan={list(_key[0])} loop={state.get('loop_count')}）")
        except Exception:
            pass
    except Exception:
        pass

def _linear_region_ron(curves: dict) -> tuple | None:
    """从 id_vd 曲线在线性区算 Ron，返回 (Ron, 该列 Vgs)。

    ⛔ 2026-10-31 口径修正（CHARTER §2.7 A2）：以前直接取「前两个正 Vds 点」，
    没确认它们落在**线性区**。若 Vds 步长是 1 V，前两点已经是 1–2 V，
    速度饱和/自热已介入，Ron 偏大，u0 反推随之偏小。

    现在的口径：
      · 线性区上界 = min(0.5 V, 10% × Vds_max)；落在区间内 ≥2 点才叫「严格线性区」
      · 点不够时退回 Vds 最小的点（至少 2 个），并在日志标注「非严格」
      · 用最小二乘斜率 dId/dVds 取倒数，不用两点差分，减少噪声
      · 仍取 Vgs 最大的那一列（导通最强，线性区特征最明确）
    """
    ks = [k for k in (curves or {}) if str(k).startswith("id_vd@")]
    if not ks:
        return None

    def _vgs(k):
        m = re.search(r"vgs=(-?[\d.]+)", str(k))
        return float(m.group(1)) if m else float("-inf")

    k = max(ks, key=_vgs)
    pts = sorted([(x, y) for x, y in (curves.get(k) or []) if x > 0 and y > 0],
                 key=lambda p: p[0])
    if len(pts) < 2:
        return None

    vmax = pts[-1][0]
    lim = min(0.5, 0.1 * vmax)
    seg = [p for p in pts if p[0] <= lim]
    strict = len(seg) >= 2
    if not strict:
        seg = pts[:2]                      # 数据太稀疏：退到最小两点，明确标注
    n = len(seg)
    mx = sum(x for x, _ in seg) / n
    my = sum(y for _, y in seg) / n
    den = sum((x - mx) ** 2 for x, _ in seg)
    if den <= 0:
        return None
    slope = sum((x - mx) * (y - my) for x, y in seg) / den   # dId/dVds
    if slope <= 0:
        return None
    ron = 1.0 / slope
    tag = f"线性区(Vds≤{lim:g}V)" if strict else "最小两点(非严格线性区)"
    print(f"         Ron 反推 ← {k} {tag}，{n} 点，Ron={ron:.4g}Ω")
    return ron, _vgs(k)

def _kb_ref_numeric(p: str) -> float | None:
    """解析知识库 extraction.ref_value 的数字（如 "33.29e-3 m^2/(V.s)"）。"""
    ref = ((((kb_params() or {}).get(p) or {}).get("extraction") or {})
           .get("ref_value"))
    m = re.match(r"\s*([-+]?[\d.]+(?:[eE][-+]?\d+)?)", str(ref or ""))
    return float(m.group(1)) if m else None

def _u0_from_lowvd_idvg(curves: dict, w_um: float = 1200.0,
                        l_um: float = 0.25) -> float | None:
    """知识库 C 迁移率（step 4）：低 Vd、低 Vg 的线性区 gm 拟合 u0。

    公式（asmhemt.va:171-173 的 mu_eff + 线性区 Id）：
        gm_lin = (W_tot/L)·Cg·mu_eff·Vds
        u0 = gm_lin / (Cg·(W_tot/L)·Vds)·[1+ua·t0+ub·t0²]
    低 Vg 时 ua/ub 项 ≈1（知识库“垂直场退化可忽略”）。

    修正三个曾导致 u0 小 1000 倍的错误：
      1. 补 Vds 因子（旧式 u0=slope/(Cg·W/L) 少了 ÷Vds）；
      2. W_tot 必须由调用方传「单指宽×nf」（旧代码传单指宽 200µm）；
      3. 取强反型**单调上升**段（30%–70% Id_max），不用亚阈段——
         Vds=0.1V 列在 Vgs>0 被栅流分流，整段拟合会得到负斜率。
    """
    ks = [k for k in (curves or {}) if str(k).startswith("Id@vds=")]
    if not ks:
        return None

    def _vds(k):
        m = re.search(r"vds=([\d.]+)", str(k))
        return float(m.group(1)) if m else float("inf")

    # 优先取 Vds≥0.2V 的最小值：0.1V 列在 Vgs>0 时被栅流分流，强反型段不单调
    _cand = [(v, k) for k, v in ((k, _vds(k)) for k in ks) if v > 0]
    if not _cand:
        return None
    _pick = min([c for c in _cand if c[0] >= 0.2], default=min(_cand))
    vds_val, k = _pick
    pts = sorted((x, y) for x, y in (curves.get(k) or []) if y > 0)
    if len(pts) < 3:
        return None
    # 单调上升段（去掉栅流分流导致的回落点）
    mono = [pts[0]]
    for _p in pts[1:]:
        if _p[1] > mono[-1][1]:
            mono.append(_p)
    if len(mono) < 3:
        return None
    ymax = max(y for _, y in mono)
    # 强反型段：刚过阈值、垂直场退化尚未起来，但已远离亚阈指数区
    seg = [(x, y) for x, y in mono if 0.30 * ymax < y < 0.70 * ymax]
    if len(seg) < 3:
        seg = mono
    n = len(seg)
    mx = sum(x for x, _ in seg) / n
    my = sum(y for _, y in seg) / n
    den = sum((x - mx) ** 2 for x, _ in seg)
    if den <= 0:
        return None
    slope = sum((x - mx) * (y - my) for x, y in seg) / den
    if slope <= 0:
        return None
    kb = kb_params()
    eps = float((kb.get("epsilon") or {}).get("default") or 0.0)
    tbar = float((kb.get("tbar") or {}).get("default") or 0.0)
    if eps <= 0 or tbar <= 0 or l_um <= 0:
        return None
    cg = eps / tbar
    wl = (w_um * 1e-6) / (l_um * 1e-6)
    u0 = slope / (cg * wl * vds_val)
    print(f"         u0 反推（知识库式）← {k} 强反型段 {n} 点 "
          f"gm={slope:.3g} A/V ÷ (Cg·W_tot/L={cg * wl:.3g} × Vds={vds_val:g})"
          f" = {u0:.3g} m²/(V·s)")
    return u0

async def _calibrate_u0_by_sim(mcp: "McpClient", ctx, curves: dict,
                               u0_est: float) -> float | None:
    """用模型仿真自标定 u0（2026-11-05）。

    解析反推 `slope/(Cg·W/L)` 假设平方律；ASM 的 Id 还乘了场/access 因子，
    实测反推值系统性偏小 8–12 倍，而且 Id 对 u0 是**亚线性**的
    （实测 u0 ×8.3 → Id ×2.27，指数≈0.4），按比例直接缩放会欠/过冲。

    做法（不引入任何新常数，只用模型自身）：
      · 取 id_vd 中 Vgs 最大、Vds 最小的点（低场线性区，u0 主导）
      · u0_a = u0_est、u0_b = 10×u0_est，各仿真一次取 Id_model
      · 在 log(Id)–log(u0) 上插值出「Id_model == Id_data」对应的 u0
    失败返回 None，调用方保留原反推值。
    """
    import subprocess
    try:
        ks = [k for k in (curves or {}) if str(k).startswith("id_vd@")]
        if not ks:
            return None

        def _vgs(k):
            m = re.search(r"vgs=(-?[\d.]+)", str(k))
            return float(m.group(1)) if m else float("-inf")

        k = max(ks, key=_vgs)
        pts = sorted((x, y) for x, y in (curves.get(k) or []) if y > 0)
        if len(pts) < 2:
            return None
        vds_lo = pts[0][0]
        id_data = pts[0][1]
        if id_data <= 0:
            return None

        src = ctx.get("source") or "data"
        model = ctx["model"]

        async def _sim_id(u0v: float) -> float | None:
            await mcp.setp(ctx, "u0", u0v)
            _dom_u0 = ((ctx.get("source_domains") or {}).get(
                ctx.get("source") or "") or "iv")
            await mcp.view_pages(ctx, None, domains={_dom_u0})
            _local = getattr(mcp, "local_curves", None)
            if callable(_local):
                # 本地后端：曲线直接取自仿真缓存
                m_curves = dict(_local(ctx) or {})
            else:
                remote_dir = (f"/tmp/MeqlabProjects/{ctx['project']}/user/"
                              f"u0cal_{u0v:.6g}")
                await mcp.call("save_sim_result", {
                    "data_source_name": src, "model_source_name": model,
                    "path": remote_dir}, timeout=300)
                r = subprocess.run([
                    "ssh", "-i", str(VM_SSH_KEY),
                    "-o", "StrictHostKeyChecking=no", VM_TARGET,
                    f"python3 /tmp/vm_shape.py {remote_dir}"],
                    capture_output=True, text=True, timeout=45)
                m_curves = {}
                for line in (r.stdout or "").splitlines():
                    if line.startswith("CURVES "):
                        try:
                            m_curves.update(json.loads(line[7:]))
                        except Exception:
                            pass
            mk = [kk for kk in m_curves if str(kk).startswith("id_vd@")]
            if not mk:
                return None

            def _vgs_of(s):
                mm = re.search(r"vgs=(-?[\d.]+)", str(s))
                return float(mm.group(1)) if mm else float("-inf")

            mk = max(mk, key=_vgs_of)
            mp = sorted((x, y) for x, y in (m_curves.get(mk) or []) if y > 0)
            return mp[0][1] if mp else None

        ua = max(abs(u0_est), 1e-6)
        ub = ua * 10.0
        ia, ib = await _sim_id(ua), await _sim_id(ub)
        if not (ia and ib and ia > 0 and ib > 0):
            return None
        slope = (math.log(ib) - math.log(ia)) / (math.log(ub) - math.log(ua))
        if abs(slope) < 1e-3:
            return None
        u0_new = math.exp(math.log(ua) +
                          (math.log(id_data) - math.log(ia)) / slope)
        u0_new = _clip_domain(u0_new, "u0")
        print(f"         u0 自标定 ← Id_data({k.split('@')[-1]},Vds={vds_lo:g})="
              f"{id_data:.3g}；u0 {ua:.4g}→Id {ia:.3g}，{ub:.4g}→Id {ib:.3g}"
              f"（指数 {slope:.2f}）⇒ u0={u0_new:.4g}")
        # 恢复原 u0，避免标定过程污染后续候选评估的起点
        await mcp.setp(ctx, "u0", u0_est)
        return u0_new
    except Exception as e:
        print(f"         (u0 自标定跳过：{type(e).__name__}: {e})")
        return None

EXEMPT_DEV = 0.10

EXEMPT_MIN_MAG = 1e-8      # 特征基线的绝对量级下限（滤掉 1e-20 这类噪声算出的假 dev）

def _apply_objective_exemption(state: AgenticState, plan: dict,
                               stage_params: list, subset: list,
                               J: dict | None = None) -> list:
    """把「目标项点名要修、但 J 局部测不出」的参数强制加入候选。

    背景（2026-10-30 实测）：模型膝点 Vknee=1.60 而目标 5.98（dev 73%），
    LLM 正确诊断并要求调 vsat，但 vsat 在 ±5% 局部扰动下 J norm 只有 0.0015，
    低于 5% utility 阈值被剔除 —— 判断对了却执行不了。
    局部 J 对「需要移动数倍」的参数天然失效，这一类必须由目标特征兜住。
    """
    try:
        terms = ((plan or {}).get("objective") or {}).get("terms") or []
        f2p = (plan or {}).get("feature_to_param") or []
        if not terms or not f2p:
            return subset
        fv_model = state.get("feature_values") or {}
        fv_base = eval_features(plan, state.get("data_curves"))
        pmap = {}
        for it in f2p:
            if isinstance(it, dict) and it.get("feature"):
                lst = pmap.setdefault(it["feature"], [])
                for p in (it.get("params") or []):
                    if p not in lst:
                        lst.append(p)
        added = []
        for t in terms:
            fn = t.get("feature") if isinstance(t, dict) else None
            if not fn:
                continue
            v, b = fv_model.get(fn), fv_base.get(fn)
            if not isinstance(v, (int, float)) or not isinstance(b, (int, float)):
                continue
            if abs(b) < EXEMPT_MIN_MAG:          # 小量级特征：dev 无意义
                continue
            dev = abs(v - b) / abs(b)
            if dev <= EXEMPT_DEV:
                continue
            for p in pmap.get(fn, []):
                if p in stage_params and p not in subset:
                    subset.append(p)
                    added.append(f"{p}←{fn}(dev {dev:.0%})")
        if added:
            print(f"         [豁免] 目标特征偏离过大，强制纳入候选：" + "、".join(added))
        return subset
    except Exception as e:
        print(f"         ⚠️ 目标特征豁免计算失败：{type(e).__name__}: {e}")
        return subset

def _vgs_at_current(pts, itarget: float):
    """在 Id-Vg 曲线上按对数电流插值出 Vgs。"""
    arr = sorted([(y, x) for x, y in pts if y > 0])       # (I, Vgs)
    for (y1, x1), (y2, x2) in zip(arr, arr[1:]):
        if y1 <= itarget <= y2 and y2 > y1:
            t = (math.log10(itarget) - math.log10(y1)) / (math.log10(y2) - math.log10(y1))
            return x1 + t * (x2 - x1)
    return None

def _voff_multi_method(curves: dict, w_um: float) -> dict | None:
    """按 SOP「多方法取 ±2σ」测 voff。

    对所有 Id-Vg 页 × 多个电流密度（0.1 / 0.5 / 1.0 mA/mm）各测一次恒流法阈值，
    取中位数当初值、σ 作为置信度（护栏容差取 ±2σ）。

    为什么必须多测（2026-10-30 实测）：单方法单页给出的 voff 没有误差带，
    搜索把它当自由变量挪了 1.3V 也没人报警；阈值整体偏 0.8V 在 12 个特征里不可见。
    """
    ks = [k for k in (curves or {}) if str(k).startswith("Id@vds=")]
    if not ks:
        return None
    w_mm = (w_um / 1000.0) if w_um and w_um > 0 else 1.0
    dens = (0.1, 0.5, 1.0)                                # mA/mm
    vals, detail = [], []
    for k in sorted(ks, key=lambda x: float(str(x).split("=")[1])):
        for d in dens:
            v = _vgs_at_current(curves[k], d * 1e-3 * w_mm)
            if v is not None:
                vals.append(v)
                detail.append((k, d, v))
    if len(vals) < 3:
        return None

    def _med(xs):
        s = sorted(xs)
        k = len(s)
        return s[k // 2] if k % 2 else (s[k // 2 - 1] + s[k // 2]) / 2.0

    # 离群剪裁（MAD，中位数绝对偏差）——Vds=0.1 页在 Vgs>0 被栅流分流，
    # 恒流交点可能落进折返区（例如 +1.44V 的错误分支），一个点就能把 σ 从
    # 0.08 拉到 1.04，让 ±2σ 硬约束形同虚设。
    med0 = _med(vals)
    mad = _med([abs(v - med0) for v in vals])
    removed = []
    if mad > 0:
        thr = 3.0 * 1.4826 * mad        # 3 倍稳健标准差
        kept = [it for it in detail if abs(it[2] - med0) <= thr]
        removed = [it for it in detail if abs(it[2] - med0) > thr]
        if len(kept) >= 3:
            detail = kept
            vals = [it[2] for it in kept]
    else:
        srt = sorted(vals)
        n = len(srt)
        med = srt[n // 2] if n % 2 else (srt[n // 2 - 1] + srt[n // 2]) / 2.0
        mean = sum(vals) / n
        sd = (sum((v - mean) ** 2 for v in vals) / n) ** 0.5
        return {"median": med, "sigma": sd, "n": n, "values": vals,
                "detail": detail, "w_mm": w_mm,
                "removed": removed}
    n = len(vals)
    med = _med(vals)
    mean = sum(vals) / n
    sd = (sum((v - mean) ** 2 for v in vals) / n) ** 0.5
    if removed:
        print(f"         voff 多方法：MAD 剔除 {len(removed)} 个离群点 "
              f"（{', '.join(f'{k}@{d:g}mA/mm→{v:.2f}V' for k, d, v in removed[:4])}"
              f"{' …' if len(removed) > 4 else ''}）")
    return {"median": med, "sigma": sd, "n": n, "values": vals,
            "detail": detail, "w_mm": w_mm, "removed": removed}

def _ensure_vth_feature(plan: dict, vth: float, sigma: float,
                        vds_ref: float, w_um: float) -> dict:
    """确保 plan 里有一条阈值特征 + 硬护栏（缺失时由代码补上）。

    plan 由 LLM 自由定义特征；实测它可能整套漏掉阈值位置（只定义斜率、膝点、
    NDC 等），于是 voff 成了唯一没有约束、又能显著改变曲线的参数 —— 被拿去
    补偿别的量，漂了 1.3V。这里把「阈值」补成硬约束。
    """
    try:
        fname = "vth_lin"
        w_mm = (w_um / 1000.0) if w_um and w_um > 0 else 1.0
        it = 0.1e-3 * w_mm
        feats = plan.setdefault("features", [])
        names = {str(f.get("name")) for f in feats if isinstance(f, dict)}
        # 模糊判重：LLM 可能已经定义了叫 vth / threshold / vth_xxx 的特征
        has_vth = any(("vth" in n.lower() or "threshold" in n.lower())
                      for n in names if n and n != "None")
        if not has_vth:
            feats.append({
                "name": fname,
                "expr": {"op": "when",
                         "curve": {"op": "log10", "curve": f"Id@vds={vds_ref:g}"},
                         "y": round(math.log10(it), 6)},
                "where": f"Id-Vg @Vds={vds_ref:g}，恒流 0.1 mA/mm",
                "note": f"阈值 {vth:.3f} V（多方法中位数，σ={sigma:.3f}，n 次测量）；代码补充",
            })
            print(f"         [补充] plan 未定义阈值特征 → 加入 vth_lin @Vds={vds_ref:g}")
        gs = plan.setdefault("guardrails", [])
        gnames = {str(g.get("feature")) for g in gs if isinstance(g, dict)}
        has_vth_g = any(("vth" in n.lower() or "threshold" in n.lower())
                        for n in gnames if n and n != "None")
        if not has_vth_g:
            # 有 σ 就用 ±2σ，没有（单方法）退回 10% 的经验容差
            tol = max(0.10, (2.0 * sigma) / max(abs(vth), 1e-9)) if sigma > 0 else 0.10
            gs.append({
                "feature": fname,
                "rule": {"type": "max_drift", "tol": round(tol, 4)},
                "severity": "hard",
                "weight": 1.0,
                "why": f"阈值是全局锚点；多方法 σ={sigma:.3f} V，容差取 ±2σ（{tol:.1%}）（代码补充）",
            })
    except Exception as e:
        print(f"         ⚠️ 阈值特征补充失败：{type(e).__name__}: {e}")
    return plan

def _ensure_ua_feature(plan: dict, curves: dict | None) -> dict:
    """plan 缺 ua 可约束特征时，按数据补一条差分 gm 压缩比。

    - 只在 stage_order 含 ua、且 feature_to_param 没有映射到 ua 时补；
    - 曲线与 Vgs 取点全部从数据动态选（不写死页名/偏置）；
    - 目标值用同一条 expr 在数据侧求值，算不出或异常则不补；
    - 修订后 objective.revision += 1，并标记 loss 口径已变化。
    """
    try:
        stages = plan.get("stage_order") or []
        ua_group = None
        for g in stages:
            ps = (g.get("params") if isinstance(g, dict) else g) or []
            if isinstance(ps, (list, tuple)) and "ua" in ps:
                ua_group = "+".join(str(p) for p in ps)
                break
        if not ua_group:
            return plan
        # 已有映射到 ua 的特征不算数——除非它是 gm/压缩类（低 Vgs 的线性区
        # 特征对 ua 不敏感，J 测不出，等于没有约束）。
        _ua_feats = [str(m.get("feature")) for m in
                     (plan.get("feature_to_param") or [])
                     if "ua" in (m.get("params") or [])]
        if any(any(t in f.lower() for t in ("gm", "compress", "slope"))
               for f in _ua_feats):
            return plan
        pages = []
        for k in (curves or {}):
            m = re.match(r"Id@vds=([\d.]+)", str(k))
            if m:
                pages.append((float(m.group(1)), k))
        if len(pages) < 2:
            return plan
        pages.sort()
        # 取 Vds 中上段的页（避开最低 Vds 页的栅流折返，也不取最极端页）
        idx = max(0, min(len(pages) - 1,
                         int(round(0.6 * (len(pages) - 1)))))
        vds_sel, curve_key = pages[idx]
        pts = sorted((x, y) for x, y in (curves.get(curve_key) or [])
                     if isinstance(y, (int, float)) and y > 0)
        if len(pts) < 6:
            return plan
        vgs_min, vgs_max = pts[0][0], pts[-1][0]
        # 上限避开折返段（若该页检测到栅流折返，取其峰值之前）
        fb = _detect_ig_foldback(curves or {}) or {}
        _fb_v = (fb.get(f"{vds_sel:g}") or {}).get("peak_vgs")
        if isinstance(_fb_v, (int, float)):
            vgs_max = min(vgs_max, float(_fb_v) - 0.2)
        if vgs_max <= vgs_min:
            return plan
        v_lo = round(vgs_min + 0.15 * (vgs_max - vgs_min), 3)
        v_mid = round(vgs_min + 0.55 * (vgs_max - vgs_min), 3)
        v_hi = round(vgs_min + 0.95 * (vgs_max - vgs_min), 3)
        if not (v_lo < v_mid < v_hi):
            return plan
        expr = {"op": "div",
                "a": {"op": "sub",
                      "a": {"op": "find_at", "curve": curve_key, "x": v_hi},
                      "b": {"op": "find_at", "curve": curve_key, "x": v_mid}},
                "b": {"op": "sub",
                      "a": {"op": "find_at", "curve": curve_key, "x": v_mid},
                      "b": {"op": "find_at", "curve": curve_key, "x": v_lo}}}
        try:
            tgt = feature_eval(expr, _drop_negative_iv(curves) if curves else {}, {})
        except Exception:
            return plan
        if not isinstance(tgt, (int, float)) or not (0.05 < float(tgt) < 5.0):
            return plan
        name = "ua_gm_ratio"
        feats = plan.setdefault("features", [])
        if any(str(f.get("name")) == name for f in feats):
            return plan
        feats.append({"name": name, "expr": expr,
                      "where": f"{curve_key}，Vgs {v_lo}/{v_mid}/{v_hi}",
                      "note": "差分 gm 比（高/中 vs 中/低），约束 ua 的迁移率压缩",
                      "valid_range": [0.0, 5.0],
                      "why_range": "差分比值非负"})
        plan.setdefault("feature_to_param", []).append(
            {"feature": name, "params": ["ua", "u0"],
             "why": "gm 压缩率由 ua 控制、量级由 u0 定",
             "confidence": "medium"})
        obj = plan.setdefault("objective", {})
        obj.setdefault("terms", []).append(
            {"feature": name, "target": round(float(tgt), 6), "weight": 0.5})
        obj["revision"] = int(obj.get("revision") or 1) + 1
        obj["revision_note"] = "补充 ua 的 gm 压缩特征（数据驱动）"
        plan["_objective_revised"] = True
        print(f"         [plan] 目标函数修订 #{obj['revision']}：补充 {name}"
              f"（{curve_key}，Vgs={v_lo}/{v_mid}/{v_hi}，"
              f"target={float(tgt):.4f}）— ua 在组 {ua_group}，目标无其约束")
    except Exception as e:
        print(f"         ⚠️ ua 特征补充失败：{type(e).__name__}: {e}")
    return plan

def _ensure_iv_core_stages(plan: dict, curves: dict | None = None) -> dict:
    """IV 核心参数组兜底（2026-11-05）。

    stage_order 完全由 LLM 生成，实测 内部实验 漏掉了 rsc+rdc（access 电阻）
    与 adosi+bdosi，导致线性区/开态无人修，IV 误差停在 0.47（同一套题的旧版
    有这两组，能到 0.21）。CV 侧已有 _ensure_cv_stage_order，这里补齐 IV 侧：
    只补「整组参数都没出现在任何 stage 里」的组，不重复、不重排。
    """
    try:
        so = plan.get("stage_order") or []
        if not so:
            return plan
        present = set()
        for st in so:
            # stage_order 允许 {"type":"couple","params":[...]} 写法（r33），
            # 必须和 effective_stages 一样读 params，否则 dict 组被当成空，
            # 核心组会被重复追加一遍（dict 组与列表组重复）。
            if isinstance(st, dict):
                st = st.get("params") or []
            if isinstance(st, (list, tuple)):
                present.update(str(x) for x in st)
            elif isinstance(st, str):
                present.add(st)
        core = [
            ["voff", "nfactor", "cdscd"],
            ["eta0", "vdscale"],
            ["u0", "ua"],
            ["rsc", "rdc"],
            ["vsat", "lambda"],
            ["rth0", "ute"],
        ]
        # r57：数据含 IG 页（Ig-Vgs）时，补栅电流参数组；gatemod 由开关控制
        # （作为开关进 switches，避免被坐标步搜成非整数值）。
        _ig_data = any(str(k).lower().startswith(("ig@", "ig_"))
                       or "ig_vg" in str(k).lower()
                       for k in (curves or {}))
        if _ig_data:
            core.append(ig_param_group())
        added = []
        for group in core:
            if any(p in present for p in group):
                continue
            g = [p for p in group if bounds_for(p)]
            if g:
                so.append(g)
                present.update(g)
                added.append("/".join(g))
        if added:
            print(f"         [plan] 补 IV 核心参数组（LLM 未排）：{added}")
        if _ig_data:
            _sw = dict(plan.get("switches") or {})
            if "gatemod" not in _sw:
                _sw["gatemod"] = 1
                plan["switches"] = _sw
                print("         [plan] 数据含 IG 页 → 建议 gatemod=1"
                      "（显式 switches 配置优先）")
        plan["stage_order"] = so
        return plan
    except Exception as e:
        print(f"         ⚠️ IV 核心组兜底失败（忽略）：{type(e).__name__}: {e}")
        return plan

def _ensure_cv_stage_order(plan: dict, curves: dict | None) -> dict:
    """CV 数据兜底：把 cgdl+vdsatcv 组提到早期阶段，并检查 Cgd 是否进入目标。

    背景（2026-10-31）：cv14/15/16 的 Cgd 一直修不好，根因不是参数无效，
    而是 plan 把 cgdl+vdsatcv 排到了后面，前面在 J 全 0 的 adosi/bdosi 上空转。
    源码 `cgdvar = cgdo - cgdl*VdseffCV`（asmhemt.va:788）：cgdl=0 时
    Cgd 完全没有 Vds 衰减，衰减比恒约 1，而数据是从 ~1 衰减到 ~0.24。
    """
    try:
        keys = [str(k) for k in (curves or {})]
        n_cgd = sum(1 for k in keys if k.startswith("Cgd@"))
        # r56：单偏置 CV 数据（如 Vgs=-6 × Vds 扫描）只有 1 条 Cgd 曲线，
        # 旧条件 n_cgd<2 会直接跳过 CV 兜底；只要数据里有 Cgd 就检查。
        if n_cgd < 1:
            return plan
        order = plan.get("stage_order") or []
        # 实例参数（w/l/nf/t…）由数据 device 决定，不应进入提参阶段
        kb = kb_params()

        def _is_instance(p):
            return str((kb.get(p) or {}).get("scope", "")).lower() == "instance"

        cleaned = []
        for grp in order:
            # 兼容 plan 的两种 stage 写法（list 或 {"type":"couple","params":[...]}）
            if isinstance(grp, dict):
                grp = grp.get("params") or []
            if not isinstance(grp, (list, tuple)):
                continue
            keep = [p for p in grp if not _is_instance(p)]
            drop = [p for p in grp if _is_instance(p)]
            if drop:
                print(f"         [补充] CV：从阶段组剔除实例参数 {drop}"
                      f"（由数据 device 决定）")
            if keep:
                cleaned.append(keep)
        if cleaned:
            order[:] = cleaned

        idx = None
        for i, grp in enumerate(order):
            if not isinstance(grp, (list, tuple)):
                continue
            low = {str(p).lower() for p in grp}
            if low & {"cgdl", "vdsatcv"}:
                idx = i
                break
        # 2026-11-05：不再“提前”。域排序（iv→cv）统一决定阶段位置，提前会让
        # CV 组插进 IV 初模中间，与“IV 先独立收敛”冲突（两条规则互相抵消）。
        # 物理理由（cgdl=0 时 Cgd 无 Vds 衰减）改由 scan 的有效性 + 域内评价体现。
        # 这里只保证组存在：plan 完全没有 cgdl/vdsatcv 时追加一次。
        if idx is None:
            order.append(["cgdl", "vdsatcv"])
            print("         [补充] CV：plan 缺 cgdl/vdsatcv 组 → 追加（不提前）")
        elif idx <= 1:
            print(f"         [检查] CV：cgdl/vdsatcv 已在 stage {idx}（不移动）")
        blob = json.dumps({"f": plan.get("features"), "o": plan.get("objective"),
                           "g": plan.get("guardrails")}, ensure_ascii=False).lower()
        if "cgd" not in blob:
            print("         ⚠️ plan 的特征/目标/护栏都未引用 Cgd —— "
                  "Cgd 误差不会被优化")
        else:
            print(f"         [检查] Cgd 已进目标（数据含 {n_cgd} 条 Cgd 曲线）")
    except Exception as e:
        print(f"         ⚠️ CV 阶段顺序检查失败：{type(e).__name__}: {e}")
    return plan

def _switch_off(v) -> bool:
    """模型整数开关是否关闭（0/0.0/'0'/False）。缺失（None）不算关闭。"""
    return v in (0, "0", 0.0, False)

def _s_stage_group(sw: dict) -> tuple[list | dict | None, str]:
    """按模型开关决定 S 阶段的参数组（r33）。

    依据 asmhemt.va（2026-11-06 核实）：
    - `rshg/xgw` 只在 `if (rgatemod!=0)` 分支里参与 `Grgeltd`（va:1089），
      rgatemod=0 时它们**不出现在任何方程里** → J 恒为 0；
    - `rsc/rdc` 在 `if (rdsmod==1)` 分支里串在 intrinsic 源漏两端（va:814），
      对 S11/S21/S22（含高频相位）有效，但它们也是 IV 参数 →
      S 阶段用显式 domain 标注，计入 S 域，最终由 QA 前全局 check 守。
    返回 (组, 原因)；组为 None 表示没有可用的 S 专属参数。
    """
    if not _switch_off(sw.get("rgatemod")):
        return ["rshg", "xgw"], "rgatemod≠0 → 栅电阻参数进方程"
    if not _switch_off(sw.get("rdsmod")):
        return ({"params": ["rsc", "rdc"], "domain": "s"},
                "rgatemod=0 → rshg/xgw 不进方程，改用 rdsmod=1 下的 rsc/rdc")
    return None, "rgatemod=0 且 rdsmod=0 → 无 S 专属有效参数"

def _ensure_s_stage_order(plan: dict, ctx: dict | None) -> dict:
    """S 数据兜底：确保 stage_order 里有 S 域参数组（r29，r33 自适应）。

    r29 假设 S 域专属参数是 rshg/xgw，但 S2S5 实测它们的 J 全零——
    根因是卡里 rgatemod=0（rshg/xgw 不进方程）。r33 改为按实际开关选组：
    rgatemod≠0 → rshg/xgw；否则 rdsmod≠0 → 显式标注 domain=s 的 rsc/rdc；
    两者都关 → 不追加（S 误差只作全局/QA 指标，不白耗搜索预算）。

    cg*/vdsatcv 仍归 CV 域——避免 S 阶段把已调好的 CV 参数拉坏。
    阶段位置由域排序放在最后（IV→CV→S），S 阶段天然使用 IV/CV 调好的卡。
    """
    try:
        doms = (ctx or {}).get("source_domains") or {}
        if "s" not in doms.values():
            return plan
        order = plan.get("stage_order") or []

        def _params_of(grp):
            if isinstance(grp, dict):
                return [str(x).lower() for x in (grp.get("params") or [])]
            return [str(x).lower() for x in grp] if isinstance(grp, (list, tuple)) else []

        # 开关来源优先级：显式配置 > plan 本次建议 > prepare 的初始实测值。
        # 2026-11-06：旧实现用 setdefault，prepare 的 rdsmod=0 压住了 plan 的
        # rdsmod=1，S 域被误判为「无可用参数」而跳过（日志 [跳过] S：…）。
        sw = dict((ctx or {}).get("model_switches") or {})
        sw.update(plan.get("switches") or {})
        sw.update((ctx or {}).get("forced_switches") or {})
        group, why = _s_stage_group(sw)

        # ① 已有 S 组：只处理「组里是 rshg/xgw 但 rgatemod=0 失效」的情况，
        #    其余（有效 rshg/xgw，或已标注 domain=s 的组）原样保留。
        for i, grp in enumerate(order):
            ps = _params_of(grp)
            is_s = (isinstance(grp, dict)
                    and str(grp.get("domain") or "").lower() == "s") \
                or (ps and _domain_of_stage("", ps) == "s")
            if not is_s:
                continue
            stale = bool(set(ps) & {"rshg", "xgw"}) and _switch_off(sw.get("rgatemod"))
            if stale and group is None:
                order.pop(i)
                print(f"         [跳过] S：{why} → 移除 S 组 {ps}")
            elif stale:
                order[i] = group
                print(f"         [替换] S：{why} → {ps} ⇒ {group}")
            plan["stage_order"] = order
            return plan

        # ② 没有 S 组：按开关追加
        if group is None:
            print(f"         [跳过] S：{why} → S 误差仅作全局/QA 指标")
            return plan
        order.append(group)
        print(f"         [补充] S：plan 缺 S 域参数组 → 追加 {group if isinstance(group, list) else group['params']}（{why}）")
        plan["stage_order"] = order
    except Exception as e:
        print(f"         ⚠️ S stage 补充失败：{type(e).__name__}: {e}")
    return plan

def _check_objective_targets(plan: dict, curves: dict | None,
                             tol: float | None = None) -> dict:
    """r62：用数据侧求值校验 objective.target，偏差超阈值改用数据值。

    LLM 在 plan 中手算/误读数据（SS 目标 100 vs 数据 70、把 W 当总宽等）
    会把搜索拉向错误方向。这里以数据为准：`|target-data|/|data|` 超过
    `search.objective_target_tol`（默认 0.2）时替换 target，并保留
    `_target_llm` 供审计。`search.objective_target_check=false` 可关闭。
    """
    try:
        if not cfg("search", "objective_target_check", default=True):
            return plan
        tol = (float(cfg("search", "objective_target_tol", default=0.2))
               if tol is None else tol)
        feats = {f.get("name"): f for f in (plan.get("features") or [])
                 if isinstance(f, dict)}
        obj = plan.get("objective") or {}
        terms = obj.get("terms") or []
        fixed = 0
        for t in terms:
            if not isinstance(t, dict):
                continue
            name = t.get("feature")
            tv = t.get("target")
            if name not in feats or not isinstance(tv, (int, float)):
                continue
            expr = feats[name].get("expr")
            if not isinstance(expr, dict):
                continue
            try:
                dv = feature_eval(expr, _drop_negative_iv(curves) if curves else {}, {})
            except Exception:
                dv = None
            if not isinstance(dv, (int, float)) or not math.isfinite(float(dv)):
                continue
            dev = abs(float(tv) - float(dv)) / max(abs(float(dv)), 1e-30)
            if dev > tol:
                t["_target_llm"] = float(tv)
                t["target"] = round(float(dv), 6)
                fixed += 1
                print(f"         [plan] 目标修正 {name}：LLM {float(tv):g} → "
                      f"数据 {float(dv):.6g}（偏差 {dev:.0%}）")
        if terms:
            print(f"         [plan] 目标-数据一致性："
                  + (f"修正 {fixed}/{len(terms)} 项" if fixed
                     else f"{len(terms)} 项均与数据一致"))
        plan["objective"] = obj
        return plan
    except Exception as e:
        print(f"         ⚠️ 目标-数据一致性检查失败：{type(e).__name__}: {e}")
        return plan

def _hint_ig_foldback(plan: dict, foldback: dict | None) -> None:
    """数据存在栅流折返、但计划没有 igddio+njgd 组时只提示。

    折返段 `Id = I_channel − Igd`，漏端负电流只由 Igd 决定。是否把它
    排进阶段表、放进哪个域，由 LLM 在 plan 或 decide 的 revise_stage_order
    里自行决定；代码不替它改计划。
    """
    if not foldback:
        return
    for st in plan.get("stage_order") or []:
        ps = (st.get("params") if isinstance(st, dict) else st) or []
        if isinstance(ps, (list, tuple)) and "igddio" in ps and "njgd" in ps:
            return
    print("         [plan] ⓘ 数据存在栅流折返，但计划未包含 igddio+njgd 组"
          "（可在 decide 用 revise_stage_order 调整）")

def _ensure_switch_stages(plan: dict, forced: dict | None) -> dict:
    """r75：显式强制开启的开关，其配套参数必须进阶段表。

    背景：config 预设 trapmod=2，但 plan 的 LLM 判断
    pulse 证据不足、建议 trapmod=0，于是 stage_order 里没有任何 trap 参数组；
    health 仍按配置强制 trapmod=2 → 模型走陷阱通路，却没有阶段拟合
    rtrap/ctrap/vofftr，pulse 域误差无法下降。
    只补「整组都没出现在任何 stage」的配套参数，不重复、不重排。
    """
    try:
        so = plan.get("stage_order") or []
        if not so or not forced:
            return plan
        present = set()
        for st in so:
            if isinstance(st, dict):
                st = st.get("params") or []
            if isinstance(st, (list, tuple)):
                present.update(str(x) for x in st)
            elif isinstance(st, str):
                present.add(st)
        added = []
        for sw, val in (forced or {}).items():
            try:
                on = int(val) != 0
            except Exception:
                on = bool(val)
            if not on:
                continue
            grp = [p for p in _SWITCH_COMPANIONS.get(str(sw), []) if bounds_for(p)]
            missing = [p for p in grp if p not in present]
            if missing:
                so.append(missing)
                present.update(missing)
                added.append(f"{sw}→{'/'.join(missing)}")
        if added:
            plan["stage_order"] = so
            print(f"         [plan] 强制开关配套参数补入阶段：{added}")
        return plan
    except Exception as e:
        print(f"         ⚠️ 强制开关配套补阶段失败（忽略）：{type(e).__name__}: {e}")
        return plan

def _enforce_domain_switches(plan: dict, ctx: dict | None) -> dict:
    """数据含 IG 源时强制 gatemod=1。

    Ig 参数（igsdio/igddio/njgs/njgd）只在 gatemod!=0 时进方程
    （asmhemt.va 栅流分支）。plan 偶尔把 IG 组排进阶段表却关掉 gatemod，
    导致该组搜索无响应、低 Vds 的 Id-Vg 也少了 Igd 分量
    （2026-11-08 实测：同一数据两次 plan，gatemod=0 时基线 0.1891→0.2287，
    `Id_Vg@vds=0.1` 0.271→0.551）。
    """
    try:
        doms = set(((ctx or {}).get("source_domains") or {}).values())
        sw = plan.get("switches")
        if "ig" in doms and isinstance(sw, dict):
            _g = sw.get("gatemod")
            if _g is None or int(float(_g)) == 0:
                sw["gatemod"] = 1
                print("         [plan] 数据含 IG 源 → gatemod 强制=1"
                      "（否则 Ig 参数不进方程、低 Vds Id 也缺 Igd 分量）")
        return plan
    except Exception as e:
        print(f"         ⚠️ 域开关一致性检查失败（忽略）：{type(e).__name__}: {e}")
        return plan

def _apply_fixed_params(plan: dict, fixed) -> dict:
    """r53：从阶段表/特征映射/joint_params 中剔除固定模型参数。

    fixed 为空时原样返回。阶段参数被全部剔除时，该阶段一并移除；
    feature_to_param 里的 params 也过滤，避免 LLM 继续引用固定参数。
    固定参数由 prepare.fixed_params 或 AGENTIC_GAN_FIXED_PARAMS 提供。
    """
    fixed = {str(k).lower() for k in (fixed or {})}
    if not fixed:
        return plan

    def _keep(ps):
        return [p for p in ps if str(p).lower() not in fixed]

    order, dropped = [], []
    for grp in plan.get("stage_order") or []:
        if isinstance(grp, dict):
            ps = _keep(grp.get("params") or [])
            if ps:
                g = dict(grp)
                g["params"] = ps
                order.append(g)
            else:
                dropped.append(grp.get("name") or grp.get("params"))
        elif isinstance(grp, (list, tuple)):
            ps = _keep(list(grp))
            if ps:
                order.append(ps)
            else:
                dropped.append(list(grp))
    plan["stage_order"] = order
    for it in plan.get("feature_to_param") or []:
        if isinstance(it, dict) and it.get("params"):
            it["params"] = _keep(list(it["params"]))
    if plan.get("joint_params"):
        plan["joint_params"] = _keep(list(plan["joint_params"]))
    if dropped:
        print(f"         [fixed] 剔除固定参数的阶段：{dropped}")
    return plan

def _ensure_cgs_rolloff(plan: dict, curves: dict | None) -> dict:
    """Cgs 峰后回落：数据高 Vgs 段下降时，补特征/护栏与 adosi+bdosi 阶段。

    依据（小书 s11 §11 p133）：ADOSI/BDOSI 调「rate of Cgs increase with Vgs」，
    可以产生峰后回落；CGSO 只定关断平台，VDSATCV 不负责 Cgs 回落。
    2026-10-31：cv_retry6 实测数据高 Vgs 段下降 6.2%，模型上升 2.3%，
    根因是 plan 里没有 adosi/bdosi、也没有 rolloff 特征。
    """
    try:
        ks = [k for k in (curves or {}) if str(k).split("@")[0] == "Cgs"]
        if not ks:
            return plan

        def _rolloff(k):
            """找「峰值在右侧、且右端低于峰值 2%」的曲线，返回 (峰位, 右端x, 回落比)。

            注意：Cgs 从关断到导通是上升的，回落发生在**导通平台之后**。
            不能拿低端和高端直接比（那样永远是上升），必须先找峰值。
            """
            pts = sorted(curves[k], key=lambda p: p[0])
            if len(pts) < 5:
                return None
            ys = [abs(y) for _, y in pts]
            ip = max(range(len(ys)), key=lambda i: ys[i])
            if ip < len(pts) * 0.4:      # 峰值在左端 → 是关断平台，不是回落
                return None
            n = max(1, len(pts) // 5)
            right = sorted(ys[-n:])[n // 2]
            if right < ys[ip] * 0.98:
                return (pts[ip][0], pts[-1][0], 1.0 - right / ys[ip])
            return None

        drops = []
        for k in ks:
            r = _rolloff(k)
            if r:
                drops.append((k, r[0], r[1], r[2]))
        if not drops:
            return plan
        k0, x_peak, x_hi, drop = max(drops, key=lambda t: t[3])

        feats = plan.get("features")
        if not isinstance(feats, list):
            feats = []
            plan["features"] = feats

        def _is_roll(pname):
            s = str(pname or "").lower()
            return any(t in s for t in
                       ("rolloff", "roll-off", "滚降", "回落"))

        fname = None
        for f in feats:
            if isinstance(f, dict) and _is_roll(f.get("name")):
                fname = f.get("name")
                break
        data_ratio = 1.0 - drop
        if fname is None:
            fname = "cgs_rolloff_ratio"
            feats.append({
                "name": fname,
                "expr": {"op": "div",
                         "a": {"op": "find_at", "curve": k0, "x": x_hi},
                         "b": {"op": "find_at", "curve": k0, "x": x_peak}},
                "where": f"{k0}：Vgs={x_hi:g} 与峰值 Vgs={x_peak:g} 的 Cgs 比",
                "note": f"数据高 Vgs 段下降 {drop:.1%}（代码补充）",
            })
            print(f"         [补充] Cgs 峰后回落 {drop:.1%} → {fname}"
                  f"（{k0}：Vgs={x_hi:g}/峰值 {x_peak:g}）")
        else:
            print(f"         [检查] plan 已有滚降特征 {fname}"
                  f"（数据比 {data_ratio:.3f}）")

        gs = plan.get("guardrails")
        if not isinstance(gs, list):
            gs = []
            plan["guardrails"] = gs
        if not any(isinstance(g, dict) and _is_roll(g.get("feature"))
                   for g in gs):
            gs.append({
                "feature": fname,
                "rule": {"type": "max_drift", "tol": 0.05},
                "severity": "hard", "weight": 0.8,
                "why": ("数据有峰后回落；模型不能继续上升（代码补充）。"
                        "注意：adosi/bdosi 仅在 QME 工作区有效，"
                        "J≈0 时应考虑 trapmod / fp1-4mod，而不是硬调"),
            })

        # 目标项：只加护栏只能否决，搜索不会主动往回落方向走
        obj = plan.get("objective")
        if not isinstance(obj, dict):
            obj = {}
            plan["objective"] = obj
        terms = obj.get("terms")
        if not isinstance(terms, list):
            terms = []
            obj["terms"] = terms
        if not any(isinstance(t, dict) and _is_roll(t.get("feature"))
                   for t in terms):
            terms.append({"feature": fname,
                          "target": round(data_ratio, 6),
                          "weight": 0.6})
            print(f"         [补充] objective 加入 {fname} "
                  f"target={data_ratio:.4f}（代码补充）")

        order = plan.get("stage_order") or []
        def _gparams(g):
            if isinstance(g, dict):
                g = g.get("params") or []
            return [str(p).lower() for p in g] if isinstance(g, (list, tuple)) else []
        has = any({"adosi", "bdosi"} & set(_gparams(g)) for g in order)
        if not has:
            order.append(["adosi", "bdosi"])
            print("         [补充] stage_order 追加 adosi+bdosi（Cgs 回落候选；"
                  "仅 QME 工作区有效，J≈0 时考虑 trapmod/fp1-4mod）")
    except Exception as e:
        print(f"         ⚠️ Cgs 回落检查失败：{type(e).__name__}: {e}")
    return plan

def _dibl_shape(vds: float, s: float) -> float:
    """DIBL 电压依赖形状函数（严格取自 asmhemt.va:702,758）。

        Vdsx = √(Vds² + 0.01) − 0.1
        f(Vds, S) = Vdsx·S / √(Vdsx² + S²)

    与源码核对后修正三点（2026-10-30）：
      · Vdsx 要减 0.1
      · 分子是 Vdsx·S，不是 √(Vdsx·S)
      · 因此 f 随 Vds 单调**递增**（10→40: 4.48→4.96）；
        配合 Voff_dibl = voff − eta0·f，高 Vds 的 Voff 更负 = 阈值更低 = 正常 DIBL。
    """
    vdsx = math.sqrt(vds * vds + 0.01) - 0.1
    den = math.sqrt(vdsx * vdsx + s * s)
    return (vdsx * s / den) if den > 0 else 0.0

def _dibl_eta0(curves: dict) -> dict | None:
    """用多个 Vds 的 Id-Vg 曲线联合拟合 ETA0 与 VDSCALE（DIBL）。

    ASM-HEMT §3.9.3 的实际形式**不是**线性的：
        Voff_DIBL(Vds) = VOFF − ETA0 · f(Vds, VDSCALE)
        f = √(Vdsx·S)/√(Vdsx²+S²)
    所以 ΔVth = ETA0 · [f(Vds_lo) − f(Vds_hi)]，不能写成 ΔVth/ΔVds。
    （2026-10-30 实测：按线性假设算出 0.0037，比真值小 ~100 倍，
      DIBL 特征仍然≈0，hard 护栏卡死。）

    做法：在同一亚阈电流处取各 Vds 的 Vgs，得 {(Vds, Vgs)}，
    再网格搜索 VDSCALE、每点对 ETA0 做线性最小二乘，取残差最小者。
    有 ≥3 个 Vds 时 ETA0 与 VDSCALE 可同时定；只有 2 个时 VDSCALE 取默认。
    """
    ks = [k for k in (curves or {}) if str(k).startswith("Id@vds=")]
    if len(ks) < 2:
        return None

    def _vds(k):
        m = re.search(r"vds=([\d.]+)", str(k))
        return float(m.group(1)) if m else None

    ks = [k for k in ks if _vds(k) is not None]
    if len(ks) < 2:
        return None
    ks.sort(key=_vds)

    def _vgs_at(pts, iref):
        arr = sorted([(y, x) for x, y in pts if y > 0])     # (I, Vgs)
        for (y1, x1), (y2, x2) in zip(arr, arr[1:]):
            if y1 <= iref <= y2 and y2 > y1:
                t = (math.log10(iref) - math.log10(y1)) / (math.log10(y2) - math.log10(y1))
                return x1 + t * (x2 - x1)
        return None

    # 各页正电流范围：公共参考电流必须落在所有页都能跨过的区间内。
    # 原实现取 min(Imax)*1e-5 作为深亚阈参考；高 Vds 页的 DIBL 会抬高电流底，
    # 这个参考常常只有低 Vds 页能跨过（demo：4 页只有 1 页），导致 eta0 不反推。
    los, his = [], []
    for k in ks:
        ys = [y for _, y in curves[k] if y > 0]
        if ys:
            los.append(min(ys))
            his.append(max(ys))
    if len(los) < 2:
        return None
    floor, ceil = max(los), min(his)       # 公共电流区间 [floor, ceil]
    if floor <= 0 or ceil <= floor:
        return {"eta0": None, "reason": "各页电流范围无交集", "iref": None}

    def _samples_at(c):
        smp = []
        for k in ks:
            v = _vgs_at(curves[k], c)
            if v is not None:
                smp.append((_vds(k), v))
        return smp

    # 候选：略高于公共下限、几何中点、原深亚阈参考。
    # 覆盖页数优先；同覆盖取更低电流（更靠近亚阈）。
    cands = [floor * f for f in (1.2, 1.5, 2.0, 3.0, 5.0)]
    cands += [math.sqrt(floor * ceil), ceil * 0.5, ceil * 1e-5]
    best = None
    for c in sorted({x for x in cands if floor < x < ceil}):
        smp = _samples_at(c)
        if len(smp) >= 2:
            key = (len(smp), -c)
            if best is None or key > best[0]:
                best = (key, c, smp)
    if best is None:
        return {"eta0": None, "reason": "无覆盖 ≥2 页的公共参考电流",
                "iref": None}
    _, iref, samples = best
    # 高 Vds 的 Vgs 更低（阈值左移）才算有 DIBL
    if samples[-1][1] >= samples[0][1]:
        return {"eta0": None, "reason": "高 Vds 未见阈值左移",
                "samples": samples, "iref": iref}

    # VDSCALE 同时拟合需要足够多的 Vds 点：3 个点拟 2 个参数会退化到网格边界
    # （实测 Cree 3 点 → eta0=1.0/vdscale=0.5，明显过拟合）。点不够就钉在知识库典型值。
    s_default = float(cfg("dibl", "vdscale_default", default=5.0))
    if len(samples) >= 4:
        cands = [1, 2, 3, 5, 8, 10, 15, 20, 30]
    else:
        cands = [s_default]
    best = None
    for s in cands:
        fs = [_dibl_shape(v, s) for v, _ in samples]
        n = len(fs)
        # 线性最小二乘：Vgs = a − eta·f
        # 符号取自 asmhemt.va：Voff_dibl = voff − eta0·f，f 随 Vds 递增，
        # 所以高 Vds 的阈值更低（更负）——负相关。eta 取正号表示 DIBL 强度。
        sf = sum(fs)
        sv = sum(v for _, v in samples)
        sff = sum(f * f for f in fs)
        sfv = sum(f * v for f, (_, v) in zip(fs, samples))
        den = n * sff - sf * sf
        if abs(den) < 1e-12:
            continue
        eta = -(n * sfv - sf * sv) / den
        a = (sv + eta * sf) / n
        resid = sum((v - (a - eta * f)) ** 2 for f, (_, v) in zip(fs, samples))
        if best is None or resid < best[0]:
            best = (resid, eta, a, s)
    if best is None or best[1] <= 0:
        return {"eta0": None, "reason": "拟合无正解", "samples": samples}
    resid, eta, a, s = best
    return {"eta0": eta, "vdscale": s, "resid": resid, "samples": samples,
            "iref": iref, "n_vds": len(samples)}

def _cgs_step_mid(curves: dict) -> float | None:
    """纯 CV 数据下，用 Cgs-Vgs 台阶中点近似阈值电压。

    口径（CHARTER §2.7 A3）：
      · 低/高平台取各自端部 20% 点的中位数（抗噪，不用 min/max）
      · 台阶中点 = (低平台 + 高平台) / 2
      · 在相邻点间第一次「由低穿高」处线性插值出 Vgs
      · 跨多个 Vds 页取中位数

    Cgs 台阶中点 ≈ 沟道形成中点 ≈ Vth；CV 数据没有 DIBL 信息，eta0 取默认
    （~1e-9），所以 voff ≈ Vth。
    """
    ks = [k for k in (curves or {}) if str(k).split("@")[0] == "Cgs"]
    vals = []
    for k in ks:
        pts = sorted(curves[k], key=lambda p: p[0])
        if len(pts) < 5:
            continue
        n = max(1, len(pts) // 5)
        lo = sorted(abs(y) for _, y in pts[:n])[n // 2]
        hi = sorted(abs(y) for _, y in pts[-n:])[n // 2]
        if hi <= 0 or hi <= lo * 1.05:      # 无明显台阶
            continue
        mid = 0.5 * (lo + hi)
        for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
            a, b = abs(y1), abs(y2)
            if (a - mid) * (b - mid) <= 0 and b != a:
                t = (mid - a) / (b - a)
                vals.append(x1 + t * (x2 - x1))
                break
    if not vals:
        return None
    return sorted(vals)[len(vals) // 2]

def _subthreshold_swing(curves: dict) -> dict | None:
    """从 Id-Vg 曲线估亚阈摆幅 SS，并判断采样是否足以可靠反推 nfactor。

    亚洲区判定（数据驱动，不写死 Vgs）：
      · 取 Imax 的 [1e-8, 0.05] 窗口 —— 约 6 个 decade，避开强反型与噪声底
      · 剔除数值底：同一数值重复出现 ≥2 次且远低于 Imax → 视为仿真器下限
      · 对数域线性拟合并算 R²

    可靠性判据（四条全满足才算 reliable）：
      n ≥ 4 个点 / Vgs 跨度 ≥ 0.3 V / 电流跨度 ≥ 2 decade / R² > 0.98

    返回 {ss_mv_dec, n, span_v, decades, r2, reliable, curve} 或 None。
    """
    # key 用 y 列名 + 条件（与 vm_shape / load_curves 保持一致）
    cands = [k for k in (curves or {}) if str(k).startswith("Id@vds=")]
    if not cands:
        return None

    def _vds(k):
        m = re.search(r"vds=([\d.]+)", str(k))
        return float(m.group(1)) if m else 1e9

    k = min(cands, key=_vds)                    # 最低 Vds：亚阈最干净
    pts = [(x, y) for x, y in (curves.get(k) or []) if y > 0]
    if len(pts) < 3:
        return None
    imax = max(y for _, y in pts)

    # 剔除数值底：某个值重复出现且远低于 Imax
    from collections import Counter
    floor, cnt = Counter(y for _, y in pts).most_common(1)[0]
    if cnt >= 2 and floor < imax * 1e-12:
        pts = [(x, y) for x, y in pts if y != floor]

    # ① 收集所有物理上可能的亚阈段（相邻点对）
    #    60~500 mV/dec：低于 60 违反热学极限，高于 500 已是强反型过渡或数值底。
    segs = []
    for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
        if y2 <= y1 or x2 <= x1:
            continue
        dl = math.log10(y2) - math.log10(y1)      # decade
        if dl <= 0:
            continue
        ss = (x2 - x1) / dl * 1000.0              # mV/dec
        if 60.0 <= ss <= 500.0:
            segs.append({"ss": ss, "x1": x1, "x2": x2, "y1": y1, "y2": y2})
    if len(segs) < 2:
        return {"reliable": False, "n": len(segs), "reason": "有效斜率段不足",
                "ss_mv_dec": None, "curve": k}

    # ② 自适应选出【斜率最稳定】的连续窗口（3~6 段）
    #    不写死电流窗口：实测同一份数据里，亚阈段 SS≈88~95，强反型 250+，
    #    数值底百万级 —— 只有"稳定"能把它们分开。
    best = None
    max_w = min(len(segs), 6)
    for w in range(3, max_w + 1):
        for st in range(len(segs) - w + 1):
            ch = segs[st:st + w]
            sss = [c["ss"] for c in ch]
            mean = sum(sss) / len(sss)
            if mean <= 0:
                continue
            cv = (sum((s - mean) ** 2 for s in sss) / len(sss)) ** 0.5 / mean
            if best is None or cv < best[0]:
                best = (cv, ch, sss)
    if best is None:
        return {"reliable": False, "n": len(segs), "reason": "无稳定段",
                "ss_mv_dec": None, "curve": k}

    cv, ch, sss = best
    srt = sorted(sss)
    med = srt[len(srt) // 2] if len(srt) % 2 else (srt[len(srt) // 2 - 1] + srt[len(srt) // 2]) / 2
    span_v = ch[-1]["x2"] - ch[0]["x1"]
    decades = math.log10(ch[-1]["y2"]) - math.log10(ch[0]["y1"])
    # 可靠性：斜率一致（cv<10%）+ 跨度够 + 段数够
    reliable = (cv < 0.10 and span_v >= 0.3 - 1e-6
                and decades >= 2.0 - 1e-9 and len(ch) >= 3)
    return {"ss_mv_dec": med, "n": len(pts), "n_seg": len(ch), "span_v": span_v,
            "decades": decades, "cv": cv, "vgs_from": ch[0]["x1"],
            "vgs_to": ch[-1]["x2"], "reliable": reliable, "curve": k}

def activation_inits(facts: dict) -> dict:
    """对知识库里声明了 activation 的参数，从数据事实算「激活初值」。

    某些参数默认值落在数据可观测范围外（如 vdsatcv 默认 100V > Vds 范围），
    搜索时该参数效应不可观测、J 差分全零、永远调不动。activation 声明它由
    哪个数据维度决定可观测范围，这里取该维度范围的中点当激活初值：
      {dim: "vds", pos: "mid"} → vdsatcv = (Vds_min + Vds_max) / 2
    数据缺该维度 → 不激活（该参数效应在数据里不可观测，保持默认即可）。
    通用：换数据 Vds 范围变，激活值自动跟着变；换参数只需知识库加一行 activation。
    """
    dims = (facts or {}).get("dimensions") or {}
    out = {}
    for name, p in kb_params().items():
        act = p.get("activation")
        if not isinstance(act, dict):
            continue
        vals = dims.get(str(act.get("dim")).lower())
        if not isinstance(vals, (list, tuple)) or len(vals) < 2:
            continue
        nums = [float(v) for v in vals if isinstance(v, (int, float))]
        if len(nums) < 2:
            continue
        lo, hi = min(nums), max(nums)
        if act.get("pos") == "mid":
            out[name] = (lo + hi) / 2
    return out

STAGES = [
    ("threshold", ["voff", "nfactor"]),          # ① 阈值/亚阈
    ("dibl", ["eta0", "vdscale"]),               # ② DIBL
    ("mobility", ["u0", "ua"]),                  # ③ 迁移率
    ("velocity", ["vsat"]),                      # ④ 速度饱和
    ("access", ["rsc", "rdc"]),                  # ⑤ access
    ("thermal", ["rth0", "ute"]),                # ⑥ 自热（形状主控，形状驱动）
    ("numeric", ["voff", "u0", "rsc"]),          # ⑦ 形状达标后补数值
]

DOMAIN_SHARED = ["u0", "rsc", "eta0", "vdscale"]

def domain_order() -> list:
    """域顺序：优先 config.search.domain_order，缺省 IV→CV→IG→S→Pulse。

    IG 后移到 IV/CV（含交叉验证）之后、S 之前。IG 由栅结二极管项
    独立驱动，与 Ids 通道参数（u0/ua/vsat）耦合弱；先联调主模型再调栅泄漏，
    避免 IG 调完又被 ua 等改动带偏（ua 对 ig 有单边敏感）。
    """
    order = cfg("search", "domain_order", default=None)
    if isinstance(order, (list, tuple)) and order:
        out = [str(x).lower() for x in order]
        # 旧配置（iv/cv/s/pulse）缺 ig；未显式列出时插在 cv 之后（其次 iv 之后），
        # 保证 IG 域有排序位置（用户仍可用 config 显式指定其它顺序）。
        if "ig" not in out:
            if "cv" in out:
                out.insert(out.index("cv") + 1, "ig")
            elif "iv" in out:
                out.insert(out.index("iv") + 1, "ig")
            else:
                out.append("ig")
        return out
    return ["iv", "cv", "ig", "s", "pulse"]

def _dom_of_param(p: str) -> str | None:
    """单个参数的域归属；未知返回 None。

    与 `_domain_of_params` 区分：后者对未知参数默认 iv，适合「组」的归属；
    单参数的域判断不能默认 iv，否则跨域过滤会把未知参数误当本域参数。
    """
    for d, pset in DOMAIN_PARAMS.items():
        if p in pset:
            return d
    return None

_PAGE_PARAM_HINTS = [
    # 前缀以 @ 开头表示“包含匹配”（S 页键形如 <源>:sp@vgs=..;vds=..）
    ("@sp@", ["rshg", "xgw", "cgso", "cgdo", "cgdl", "rsc", "rdc"]),
    ("id_vg", ["voff", "nfactor", "cdscd", "eta0", "vdscale"]),
    ("id_vd", ["u0", "vsat", "rth0", "rsc", "rdc"]),
    ("cgs", ["cgso"]),
    ("cgd", ["cgdo", "cgdl", "vdsatcv"]),
    ("cds", ["cdso", "cj0", "aj", "dj"]),
    # IG 页（Ig_Vgs）与 IV 同权：页级诊断要能直接指向栅漏电参数
    ("ig", ["igsdio", "igddio", "njgs", "njgd", "ktgs", "ktgd"]),
    # S 曲线键（S11@… / S21@…）：输入匹配看电容/栅电阻，增益看跨导与寄生
    ("s11", ["cgso", "cgdo", "cgdl", "rshg", "xgw", "rsc", "rdc"]),
    ("s21", ["u0", "vsat", "lg", "ld", "ls", "rsc", "rdc"]),
]

def _page_diagnostics(state: dict, threshold: float = 0.12) -> dict:
    """页级诊断（r13）：最差页 + 趋势 + 可能的参数 + 页级门。

    注入 decide，让 LLM 知道「哪一页最差、在恶化还是改善、该动哪些参数」；
    只作提示，不进入 loss（避免硬权重把全局搜索带偏）。
    """
    per = state.get("per_page") or {}
    if not per:
        return {}
    hist = state.get("per_page_history") or []
    old = (hist[-3].get("per") if len(hist) >= 3 and isinstance(hist[-3], dict) else None)
    resid = state.get("page_residuals") or {}
    stages = effective_stages(state)
    items = []
    for p, e in per.items():
        if not isinstance(e, (int, float)):
            continue
        dlt = (e - old[p]) if (old and isinstance(old.get(p), (int, float))) else None
        hints = []
        low = str(p).lower()
        for pref, ps in _PAGE_PARAM_HINTS:
            if (pref.startswith("@") and pref[1:] in low) or low.startswith(pref):
                hints = ps
                break
        # hint_stage：当前阶段表里包含任一 hint_params 的 stage
        hint_stage = None
        for i, (sname, sparams) in enumerate(stages):
            if set(hints) & set(sparams or []):
                hint_stage = {"index": i, "name": sname,
                              "domain": _domain_of_stage(sname, sparams)}
                break
        items.append({
            "page": p, "err": round(float(e), 4),
            "domain": _domain_of_page(p),
            "delta_3r": None if dlt is None else round(float(dlt), 4),
            "trend": ("worsening" if (dlt is not None and dlt > 0.01)
                      else "improving" if (dlt is not None and dlt < -0.01)
                      else "flat"),
            "hint_params": hints, "hint_stage": hint_stage,
            # r23：残差形态（整体偏移 vs 正负交替）——页误差标量看不出这个
            "resid": resid.get(p) or {},
        })
    items.sort(key=lambda x: -x["err"])
    _worst = items[0] if items else {}
    _rs = (_worst.get("resid") or {})
    _shape = _rs.get("shape")
    _hint = ("最差页需单独分析：先看 resid.shape——"
             "offset_high/offset_low（整条同号）→ 平台/电平参数；"
             "alternating（正负交替）→ 形状/拐点参数。"
             if _shape else "最差页需单独分析，但本轮没有残差形态（曲线导出缺失）")
    return {
        "worst": items[:3],
        "worst_page": _worst.get("page"),
        "worst_domain": _worst.get("domain"),
        "worst_analysis_hint": _hint,
        "worsening": [x for x in items if x["trend"] == "worsening"][:5],
        "page_gate": {
            "threshold": threshold,
            "violating": [x["page"] for x in items if x["err"] > threshold][:10],
            "max_err": round(max(x["err"] for x in items), 4),
        },
    }

def _domain_diagnostics(state: dict, threshold: float = 0.12,
                        gap_tol: float = 0.02) -> dict:
    """域级诊断（r24）：每域平均/最差页/残差形态/页级门 + 最差域与次差域 gap。

    页级诊断回答“这一页怎么修”；域级诊断回答“联调时先回哪个域、值不值得回”。
    只作提示，不直接改动作（动作仍由 decide/gate 决定）。
    """
    per = state.get("per_page") or {}
    de = state.get("domain_errors") or {}
    resid = state.get("page_residuals") or {}
    by_dom = {}
    for p, e in per.items():
        if isinstance(e, (int, float)):
            by_dom.setdefault(_domain_of_page(p), []).append((p, float(e)))
    doms = {}
    for d, items in by_dom.items():
        items.sort(key=lambda x: -x[1])
        p, e = items[0]
        rs = resid.get(p) or {}
        hints = []
        low = str(p).lower()
        for pref, ps in _PAGE_PARAM_HINTS:
            if low.startswith(pref):
                hints = ps
                break
        doms[d] = {
            "avg": round(float(de.get(d, sum(v for _, v in items) / len(items))), 4),
            "n_pages": len(items),
            "worst_page": p,
            "worst_err": round(e, 4),
            "worst_resid": {"shape": rs.get("shape"),
                            "mean_rel": rs.get("mean_rel")},
            "page_gate_violating": [pp for pp, ee in items if ee > threshold][:6],
            "hint_params": hints,
        }
    order = sorted(doms, key=lambda d: -doms[d]["avg"])
    worst = order[0] if order else None
    second = order[1] if len(order) > 1 else None
    gap = (round(doms[worst]["avg"] - doms[second]["avg"], 4)
           if worst and second else None)
    _need = bool(worst and second and gap is not None and gap > gap_tol)
    return {
        "domains": doms,
        "worst_domain": worst,
        "second_worst": second,
        "gap": gap,
        "gap_tol": gap_tol,
        "hint": ("联调/联合微调时先单独分析 worst_domain：看其 worst_page 的残差形态"
                 "（offset→平台参数，alternating→形状/拐点），再决定是否在回访预算内"
                 "优先回到该域；回访前检查 second_worst 是否会被拖坏"
                 if _need else
                 "各域差距不大（gap ≤ tol），不需要专门回访最差域"),
    }

def _has_ig_data(curves: dict | None) -> bool:
    return any(_domain_of_page(k) == "ig" for k in (curves or {}))

def _init_eval_domains(ctx: dict | None, main_dom: str | None) -> set:
    """初模/健康检查的评估域：主域 + IG（若有 IG 数据）。

    r83：IG 独立成域后 IV 主域只含 Id 页；但 IG 初值（igsdio/njgs）以及
    health/init 的基线必须包含 Ig 页，否则 IG 初值候选无法被裁决、基线也
    无法与「默认+plan 典型值」候选比较。
    """
    ds = {main_dom} if main_dom else {"iv"}
    if main_dom == "iv" and _has_ig_data((ctx or {}).get("data_curves")):
        ds.add("ig")
    return ds

async def _export_curves_for(mcp, ctx, tag: str, src: str) -> dict:
    """导出单个数据源的模型曲线（save_sim_result → vm_shape 解析）。

    本地后端（HSPICE）：曲线直接取自仿真缓存，先触发一次 view_pages
    确保缓存对应当前参数点。
    """
    _local = getattr(mcp, "local_curves", None)
    if callable(_local):
        try:
            await mcp.view_pages(ctx, ctx.get("_jac_profile"))
        except Exception:
            pass
        return dict(_local(ctx) or {})
    import subprocess
    proj = ctx.get("project") or "unknown"
    remote_dir = f"/tmp/MeqlabProjects/{proj}/user/{tag}_{src}"
    await mcp.call("save_sim_result", {
        "data_source_name": src,
        "model_source_name": ctx.get("model") or "MYHEMT_N",
        "path": remote_dir}, timeout=300)
    r = subprocess.run([
        "ssh", "-i", str(VM_SSH_KEY),
        "-o", "StrictHostKeyChecking=no", VM_TARGET,
        f"python3 /tmp/vm_shape.py {remote_dir}"],
        capture_output=True, text=True, timeout=45)
    out = {}
    for line in (r.stdout or "").splitlines():
        if line.startswith("CURVES "):
            try:
                out.update(json.loads(line[7:]))
            except Exception:
                pass
    return out

async def _init_guard_violations(mcp, ctx, plan, tag: str, domains=None) -> list:
    """初值候选的 hard 护栏检查（返回违反的特征名列表）。

    与 fit 的候选拒绝同一口径：导出本域曲线后跑 eval_guardrails。
    导出失败/无曲线时返回 []（无法判断时不误杀候选）。
    """
    if not (plan or {}).get("guardrails"):
        return []
    _sd = ctx.get("source_domains") or {}
    _all = [ctx.get("source") or "data"] + list((ctx.get("extra_paths") or {}).keys())
    srcs = [s for s in _all if not domains or _sd.get(s) in domains] or _all[:1]
    curves = {}
    for src in srcs:
        try:
            curves.update(await _export_curves_for(mcp, ctx, tag, src))
        except Exception:
            pass
    if not curves:
        return []
    try:
        g = eval_guardrails(plan, model_curves=curves,
                            data_curves=ctx.get("data_curves") or {})
        return [x.get("name") for x in g
                if x.get("severity") == "hard" and x.get("status") == "violated"]
    except Exception:
        return []

def _ig_log_from_curves(curves, data_curves) -> float | None:
    """用已导出的曲线计算 IG 对数域平均误差（纯计算，无 MCP 调用）。"""
    try:
        d = log_domain_errors(curves or {}, data_curves or {})
        vals = [v for k, v in d.items() if str(k).lower().startswith("ig")]
        return sum(vals) / len(vals) if vals else None
    except Exception:
        return None

async def _ig_log_err(mcp, ctx, tag: str) -> float | None:
    """IG 页的对数域误差（导出曲线后计算）。

    线性 (RMS+MAX)/2 对 IG 失真（跨 9 个数量级、少数大电流点主导），
    因此 IG 页统一用对数误差。
    """
    try:
        src = "ig_vg" if "ig_vg" in ((ctx or {}).get("extra_paths") or {}) else None
        if not src:
            return None
        curves = await _export_curves_for(mcp, ctx, tag, src)
        return _ig_log_from_curves(curves, (ctx or {}).get("data_curves") or {})
    except Exception:
        return None

async def _eval_with_ig_log(mcp, ctx, profile, domains, tag: str):
    """域内评估：Id 页用线性误差，IG 页用对数误差，合并为页平均。

    只对包含 ig 的评估域生效；其它域/导出失败时回退原线性 agg。
    返回值 (agg, per)。
    """
    agg, per = await mcp.view_pages(ctx, profile, domains=domains)
    if not domains or "ig" not in domains:
        return agg, per
    id_vals = [float(v) for p, v in (per or {}).items()
               if _domain_of_page(p) != "ig" and isinstance(v, (int, float))]
    ig_log = await _ig_log_err(mcp, ctx, tag)
    if id_vals and ig_log is not None:
        return (sum(id_vals) + ig_log) / (len(id_vals) + 1), per
    return agg, per

def _best_scope_global(state: dict, dom: str | None) -> bool:
    """best 口径。

    A/B 初模（IV/IG/CV 尚未跨域）：只按本域最优比较与回滚；
    C 交叉验证 / D refine / S / PIV：全局估计与本域都看。

    初模阶段的域内 err/loss 与其它域不可比（IV 0.11 与 CV 0.64 只是口径不同），
    旧版用全局 min 会把 CV 的进展判成「劣于历史最优」，试验失败就回滚到
    IV 参数、把 CV 参数清回初值（CV 0.64 回滚后变 6.58）。
    """
    if not dom:
        return True
    if dom in ("s", "pulse"):
        return True
    if state.get("refine_done"):
        return True
    if state.get("cross_domain_switched"):
        return True
    # 兼容旧断点（无 cross_domain_switched 字段）：已出现多个域的误差记录
    # 说明已经切过域，按 C 阶段口径处理。
    _de = state.get("domain_errors") or {}
    if len([k for k in _de if k in ("iv", "ig", "cv", "s", "pulse")]) >= 2:
        return True
    if len(state.get("scan_domains") or []) >= 2:
        return True
    return False

def _global_err_estimate(state: dict, dom: str | None,
                         agg: float | None) -> float | None:
    """跨域可比的「全域估计」= 各域最近误差均值（当前域用 agg 覆盖）。

    只有联调/refine/S/PIV 才用它比较 best；初模阶段不调用。
    """
    de = dict(state.get("domain_errors") or {})
    if dom and isinstance(agg, (int, float)):
        de[dom] = agg
    vals = [v for v in de.values()
            if isinstance(v, (int, float)) and v < 1e8]
    if not vals:
        return agg if isinstance(agg, (int, float)) else None
    return sum(vals) / len(vals)

def _s_root_cause_hint(state: dict) -> str:
    """r35：S/Pulse 阶段的最差页 → 可能根因域（注入 decide）。

    依据（S2S5 实测）：S 最差页集中在 vgs≈−3、高 Vds，而 CV 最差页是
    cgd_vds40（0.26）；两者对齐说明 S 的偏差可能由 CV 的 Cgd 传导，
    应先回访 CV（cgdl/vdsatcv），而不是在 S 里盲调 cgdo/cgdl。
    """
    try:
        stages = effective_stages(state)
        st = int(state.get("stage", 0))
        if st >= len(stages):
            return "（不在 S/Pulse 阶段）"
        _g = stages[st]
        dom = _domain_of_stage(_g[0], _g[1] if len(_g) > 1 else None)
        if dom not in ("s", "pulse"):
            return "（不在 S/Pulse 阶段）"
        pdiag = state.get("page_diagnostics") or {}
        worst = (pdiag.get("worst") or [{}])[0]
        page = str(worst.get("page") or "")
        dd = state.get("domain_diagnostics") or {}
        doms = dd.get("domains") or {}
        cv = doms.get("cv") or {}
        iv = doms.get("iv") or {}
        hints = []
        m = re.search(r"vgs=([-+0-9.eE]+)", page)
        vgs = float(m.group(1)) if m else None
        if vgs is not None and vgs <= -2.5:
            hints.append(
                "S 最差页在亚阈/关断（vgs≤−2.5）→ 常见根因是 CV 的 Cgd/Cds "
                "未收敛或 IV 的 Ron/亚阈未收敛；先查下面的 CV/IV 最差页，"
                "必要时回访 CV（cgdl/vdsatcv）或 IV（rsc/rdc/vsat）")
        _cwe = cv.get("worst_err")
        if isinstance(_cwe, (int, float)) and _cwe > 0.10:
            hints.append(f"CV 最差页 {cv.get('worst_page')}={_cwe:.3f} >0.10，"
                         "S 偏差可能由它传导（先回访 CV 再调 S）")
        _iwe = iv.get("worst_err")
        if isinstance(_iwe, (int, float)) and _iwe > 0.10:
            hints.append(f"IV 最差页 {iv.get('worst_page')}={_iwe:.3f} >0.10，"
                         "先回访 IV（rsc/rdc/vsat）再调 S")
        # r52：S 派生指标（Y→Cgd/Cgs、h21→Ft、MAG→Fmax）判别根因，
        #   比只看 |S| 的曲线误差更能区分「电容错」还是「寄生/栅电阻错」。
        _sdv = state.get("s_derive") or {}
        _rows = [v for src in _sdv.values() for v in (src or {}).values()
                 if isinstance(v, dict)]
        if _rows:
            def _mx(key):
                vs = [abs(r[key]) for r in _rows
                      if isinstance(r.get(key), (int, float))]
                return max(vs) if vs else None
            _cgd, _cgs = _mx("cgd_lf"), _mx("cgs_lf")
            _ft = max([_mx("ft_ghz") or 0.0, _mx("fmax_ghz") or 0.0])
            if _cgd is not None and _cgd > 0.10:
                hints.append(f"S 派生 Cgd 最大偏差 {_cgd:.0%} >10% → 根因偏 CV："
                             "先回访 CV 调 cgdo/cgdl/vdsatcv，再回 S")
            if _cgs is not None and _cgs > 0.10:
                hints.append(f"S 派生 Cgs 最大偏差 {_cgs:.0%} >10% → 调 cgso"
                             "（或回访 CV 的 cgso+cgdo），跨域耦合可能需 custom_stage")
            if _ft > 0.15 and (_cgd is None or _cgd <= 0.10) \
                    and (_cgs is None or _cgs <= 0.10):
                hints.append(f"S 派生 Ft/Fmax 最大偏差 {_ft:.0%} >15% 但电容偏差正常"
                             " → 根因偏寄生/栅电阻：rsc/rdc（rdsmod=1 生效）、"
                             "rshg/xgw（rgatemod≠0 才生效）")
        if not hints:
            hints.append("S 最差页与 IV/CV 最差页无明显对应：优先检查 rsc/rdc"
                         "（rdsmod=1 时串在 intrinsic 两端）与高频寄生；"
                         "若 rgatemod=0，rshg/xgw 不参与方程，不要浪费轮次")
        return "\n".join(hints)
    except Exception as e:
        return f"（溯源提示生成失败：{type(e).__name__}）"

def _detect_ig_foldback(curves: dict | None) -> dict | None:
    """检测 Id-Vg 正栅压段的栅流折返（端口 Id 峰值后回落/变负）。

    Vgs>0 时栅结正偏、Ig 指数上升；栅漏二极管把漏端电流分流
    （Id = I_channel − Igd），外部 Id 在峰值后回落甚至为负。
    该段残差不能拿沟道参数（voff/u0/vsat）去补偿。

    返回 {vds: {peak_vgs, peak_id, end_vgs, end_id, depth_pct,
                ig_at_peak, ig_at_end}}；无折返返回 None。
    """
    out = {}
    for k in (curves or {}):
        m = re.match(r"Id@vds=([\d.]+)", str(k))
        if not m:
            continue
        vds = float(m.group(1))
        pts = sorted((x, y) for x, y in (curves.get(k) or [])
                     if isinstance(y, (int, float)))
        if len(pts) < 5:
            continue
        pk = max(range(len(pts)), key=lambda i: pts[i][1])
        if pk >= len(pts) - 1:
            continue
        peak_v, peak_i = pts[pk]
        end_v, end_i = pts[-1]
        if peak_i <= 0 or end_i >= peak_i * 0.98:
            continue
        down = [p for p in pts[pk + 1:] if p[1] < peak_i]
        if len(down) < 3:
            continue
        igk = f"Ig@vds={vds:g}"
        ig_pts = sorted((x, y) for x, y in (curves.get(igk) or [])
                        if isinstance(y, (int, float)))

        def _ig_at(x):
            for (x1, y1), (x2, y2) in zip(ig_pts, ig_pts[1:]):
                if x1 <= x <= x2 and x2 != x1:
                    return round(y1 + (y2 - y1) * (x - x1) / (x2 - x1), 6)
            return None

        out[f"{vds:g}"] = {
            "peak_vgs": round(peak_v, 3),
            "peak_id": peak_i,
            "end_vgs": round(end_v, 3),
            "end_id": end_i,
            "depth_pct": round((peak_i - end_i) / abs(peak_i) * 100.0, 1),
            "ig_at_peak": _ig_at(peak_v),
            "ig_at_end": _ig_at(end_v),
        }
    return out or None

def _effect_evidence(curves: dict | None, facts: dict | None) -> dict:
    """r69：从数据计算效应证据，供 plan 选择 switches/初值。

    - ig：Ig 曲线条数、最大 |Ig|、首次 Ig≥1e-6 的 Vgs、igsdio 初值提示；
    - ron：线性区 Ron（rdsmod=1 时 rsc/rdc 可由 Ron/膝点约束）；
    - temperature：data_facts 中 t 的取值数；
    - pulse / s_parameters：是否存在对应数据。
    只报事实，不替 LLM 做决定。
    """
    out = {}
    try:
        ig = {k: v for k, v in (curves or {}).items()
              if str(k).startswith("Ig@")}
        if ig:
            mx = max(abs(y) for pts in ig.values() for _, y in pts)
            on = None
            for pts in ig.values():
                for x, y in pts:
                    if abs(y) >= 1e-6:
                        on = x if on is None else min(on, x)
                        break
            geo = (facts or {}).get("geometry") or {}
            _w_um, _l_um = geo.get("w_total_um"), geo.get("l_um")
            _area = None
            if _w_um and _l_um:
                _area = float(_w_um) * 1e-6 * float(_l_um) * 1e-6
            out["ig"] = {
                "n_curves": len(ig),
                "max_abs_A": mx,
                "first_on_vgs": on,
            }
            if _area:
                # igsdio/igddio 是二极管**饱和**电流密度（A/m²），且电流
                # 还要乘指数项：Igs = W·L·nf·igsdio·(exp(Vgs/(njgs·Vt))−1)
                # （refs/asm-hemt/vacode/asmhemt.va:800-803）。
                # 2026-11-06：先给过“峰值/面积=3.56e8”当 igsdio，差指数项
                # ~3e13；这里只报事实密度并写明公式，具体 igsdio 由 LLM 按
                # 开启点与 njgs 反推（实测 LLM 能给出正确的 1e-5 量级）。
                out["ig"].update({
                    "gate_area_m2": _area,
                    "peak_current_density_A_per_m2": mx / _area,
                    "note": ("igsdio/igddio 是二极管饱和电流密度（A/m²）："
                             "Igs = W·L·nf·igsdio·(exp(Vgs/(njgs·Vt))−1)"
                             "（asmhemt.va:800-803）。峰值电流密度 "
                             f"{mx / _area:.3g} A/m² 不能直接当 igsdio，"
                             "需除以指数项（Vgs≈2 V、njgs≈2.5 时约 3e13）。"),
                })
    except Exception:
        pass
    try:
        ron = _linear_region_ron(curves or {})
        if ron:
            out["ron"] = {
                "ohm": ron[0], "vgs": ron[1],
                "note": "线性区可约束 access 电阻；rdsmod=1 时 rsc/rdc 可调",
            }
    except Exception:
        pass
    dims = (facts or {}).get("dimensions") or {}
    ts = dims.get("t") or []
    if isinstance(ts, (list, tuple)) and len(ts) > 1:
        out["temperature"] = {"values": list(ts)[:8], "n": len(ts)}
    if any(str(k).startswith("pulse") for k in (curves or {})) \
            or "time" in dims or "tstop" in dims:
        out["pulse"] = True
    if any(str(k).startswith(("sp@", "spar", "s11", "s12", "s21", "s22"))
           or "sp(" in str(k).lower()
           for k in (curves or {})) or "freq" in dims:
        out["s_parameters"] = True
    return out

def _domain_profile(state, ctx: dict | None = None) -> dict:
    """plan 期的全域画像：数据里有哪些域、多少页、共享参数、建议顺序。

    纯代码、无副作用；plan_node 把它并入 data_facts 注入 LLM（不改模板占位符）。
    """
    pages: dict[str, list] = {}
    for name in (state.get("data_curves") or {}):
        pages.setdefault(_domain_of_page(name), []).append(name)
    # 额外源（IG/CV/S/Pulse）的曲线不一定进 data_curves，但它们的域必须
    # 出现在画像里——否则 LLM 会认为「数据没有 Ig」，把 gatemod 关掉。
    for _src, _dom in ((ctx or {}).get("source_domains") or {}).items():
        if _dom and _dom not in pages:
            pages.setdefault(_dom, []).append(f"{_src}:source")
    order = domain_order()
    present = [d for d in order if d in pages]
    return {
        "order": order,
        "present": present,
        "counts": {d: len(v) for d, v in pages.items()},
        "pages": {d: sorted(v)[:12] for d, v in pages.items()},
        "conflicts": list(DOMAIN_SHARED),
        "hint": ("stage_order 请按 order 组织，只排 present 里的域；"
                 "conflicts 里的参数跨域共享，相关组放在 IV 域尾部或单独联调组"),
    }

_WARNED_STAGE_DROP: set = set()

def _order_stages_by_domain(stages: list[tuple[str, list[str]]],
                            order: list | None = None) -> list:
    """按 config.search.domain_order 对阶段做稳定排序（只重排，不增删）。

    关闭 domain_reorder 时原样返回；同域阶段保持原相对顺序（sorted 稳定）。
    order 可显式传入——恢复运行时用旧顺序重建旧表，再按新表迁移索引。
    """
    if not cfg("search", "domain_reorder", default=True):
        return stages
    order = list(order) if order else domain_order()
    idx = {d: i for i, d in enumerate(order)}
    base = len(order)
    return sorted(stages, key=lambda s: idx.get(
        _domain_of_stage(s[0], s[1] if len(s) > 1 else None), base))

def _filter_start_domain(stages: list) -> list:
    """入口域过滤（r30）：AGENTIC_GAN_START_DOMAIN=s 时只保留该域阶段。

    用途：IV/CV 已经调好（断点参数），S/Pulse 提参直接进入对应域，
    不再重复搜索其他域。未设置时行为完全不变。
    """
    sd = (os.environ.get("AGENTIC_GAN_START_DOMAIN")
          or str(cfg("search", "start_domain", default="") or "")).strip().lower()
    if not sd:
        return stages
    keep = [s for s in stages
            if _domain_of_stage(s[0], s[1] if len(s) > 1 else None) == sd]
    # r35：S/Pulse 不是孤立域——S 的偏差常源于 IV/CV 未收敛，且共享参数
    # 跨域耦合。入口 s/pulse 时额外保留「含共享参数的 IV/CV 阶段」作为
    # 回访目标（decide 可回跳，domain_rollback_budget 限制次数）。
    if keep and sd in ("s", "pulse"):
        _shared_keys = {"cgdl", "vdsatcv", "cgdo", "cgso", "vsat", "rsc",
                        "rdc", "u0", "eta0", "vdscale"}
        back = [s for s in stages
                if _domain_of_stage(s[0], s[1] if len(s) > 1 else None)
                in ("iv", "cv") and set(s[1]) & _shared_keys]
        if back:
            print(f"         [stages] 入口域 {sd}：保留 {len(keep)} 个本域阶段"
                  f" + {len(back)} 个共享参数回访组")
            return keep + back
    if keep:
        print(f"         [stages] 入口域 {sd}：只保留 {len(keep)}/{len(stages)} 个阶段")
        return keep
    print(f"         [stages] ⚠️ 入口域 {sd} 下没有阶段 → 回退全阶段")
    return stages

def _dedup_stages(out: list[tuple[str, list[str]]]) -> list[tuple[str, list[str]]]:
    """去掉参数集完全相同的重复阶段（保留首次出现）。

    plan 把 voff/nfactor、eta0/vdscale、u0/ua 等组写了两遍
    （一次 IV 初段、一次细节段，都没有 domain 标注），fit 会把同样的搜索
    完整跑两次，白白消耗仿真时间。
    """
    seen, res = set(), []
    for name, ps in out:
        key = (name, tuple(sorted(ps)))
        if key in seen:
            print(f"         [plan] 重复阶段已合并：{name}")
            continue
        seen.add(key)
        res.append((name, ps))
    return res

def effective_stages(state: AgenticState,
                     order_override: list | None = None) -> list[tuple[str, list[str]]]:
    """实际生效的阶段表：plan.stage_order 优先，否则回退 STAGES。

    fit 与 decide 必须用同一份 —— 否则阶段编号和实际调参组会对不上。
    返回前按域（IV→CV→IG→S→Pulse）稳定排序（domain_reorder 可关）。
    order_override 用于恢复时重建旧顺序（索引迁移）。
    """
    plan_order = (state.get("plan") or {}).get("stage_order") or []
    if plan_order:
        out = []
        for grp in plan_order:
            # stage_order 支持两种写法：["p1","p2"] 或
            # {"type":"couple","params":[...],"direction":{...}}（2026-10-31）
            # r33：dict 可带 domain 显式标注（例：S 阶段用 IV 共享参数 rsc/rdc），
            # 编码进阶段名 "s:rsc+rdc"，供 _domain_of_stage / 入口域过滤使用。
            dom = None
            if isinstance(grp, dict):
                dom = str(grp.get("domain") or "").strip().lower() or None
                if not dom and grp.get("domains"):
                    dom = "+".join(str(d).strip().lower()
                                   for d in grp.get("domains") if d)
                grp = grp.get("params") or []
            if not isinstance(grp, (list, tuple)):
                continue
            # 只要知识库里能查到范围就保留（不再只认 14 个核心参数）
            ps = [p for p in grp if bounds_for(p)]
            drop = [p for p in grp if not bounds_for(p)]
            if drop and tuple(drop) not in _WARNED_STAGE_DROP:
                _WARNED_STAGE_DROP.add(tuple(drop))
                print(f"         ⚠️ 阶段组 {grp} 里 {drop} 不在参数知识库 → 已剔除；"
                      f"该组阶段编号会与 plan.stage_order 错位")
            if ps:
                name = "+".join(ps)
                if dom and all(d in ("iv", "ig", "cv", "s", "pulse")
                               for d in dom.split("+")):
                    name = f"{dom}:{name}"
                out.append((name, ps))
        if out:
            return _filter_start_domain(
                _dedup_stages(_order_stages_by_domain(out, order_override)))
    # r73：plan 失败回退静态表时，IG 页若存在也要有 IG 阶段——否则数据里有
    # Ig_Vg、阶段表里却没人修它（IG 参数成为「二等公民」的隐蔽入口）。
    _fb = list(STAGES)
    _cv = state.get("data_curves") or {}
    _has_ig = any(str(k).lower().startswith(("ig@", "ig_"))
                  or "ig_vg" in str(k).lower() for k in _cv)
    if _has_ig and not any(set(ig_param_group()) & set(ps) for _, ps in _fb):
        _g = [p for p in ig_param_group() if bounds_for(p)]
        if _g:
            _fb.append(("gate_leak", _g))
    return _filter_start_domain(
        _dedup_stages(_order_stages_by_domain(_fb, order_override)))

_LEGACY_DOMAIN_ORDER = ["iv", "ig", "cv", "s", "pulse"]

def _stage_table_sig(stages) -> str:
    """阶段表签名：按 (name, 参数集合) 串联，用于判断断点是否同一张表。"""
    return "|".join(f"{t[0]}:{','.join(sorted(t[1]))}" for t in stages)

def _remap_stage_indices(state: dict) -> dict:
    """域顺序调整后，旧断点的 stage / visited_stages 索引迁移。

    阶段表只重排、不增删，用 (name, 参数集合) 签名一一对应。
    返回 {"stage": 新索引, "visited_stages": [...]}；无法迁移时返回 {}。

    只有断点确实按「旧域顺序」保存时才迁移：state 里的 stage 是运行时新表的
    索引，用 LEGACY 旧表去解释它会把索引搬到错误的组（实测：stage 8 的
    cgso 被搬到 11 的 rtrap 组，CV 域被跳过）。因此无签名/签名不符时跳过。
    """
    try:
        old = effective_stages(state, order_override=_LEGACY_DOMAIN_ORDER)
        new = effective_stages(state)
    except Exception as e:
        print(f"[stages] ⚠️ 索引迁移失败：{e}")
        return {}
    _cur_sig = _stage_table_sig(new)
    _saved = state.get("stage_table_sig")
    if _saved is None:
        print("[stages] 断点无阶段表签名 → 跳过索引迁移（按当前表解释 stage）")
        return {}
    if _saved == _cur_sig:
        return {}
    if _saved != _stage_table_sig(old):
        print("[stages] 断点阶段表与旧域顺序不符 → 跳过索引迁移")
        return {}

    def _sig(t):
        return (t[0], tuple(sorted(t[1])))

    if [_sig(t) for t in old] == [_sig(t) for t in new]:
        return {}
    if len(old) != len(new):
        print(f"[stages] ⚠️ 域顺序变化但阶段数不同（{len(old)}→{len(new)}），"
              f"跳过索引迁移")
        return {}
    pos: dict = {}
    for i, t in enumerate(new):
        pos.setdefault(_sig(t), []).append(i)
    used: dict = {}
    mapping: dict = {}
    for i, t in enumerate(old):
        k = _sig(t)
        j = used.get(k, 0)
        if j >= len(pos.get(k, [])):
            print("[stages] ⚠️ 阶段签名对不上，跳过索引迁移")
            return {}
        mapping[i] = pos[k][j]
        used[k] = j + 1
    st_old = int(state.get("stage", 0) or 0)
    st_new = mapping.get(st_old, st_old)
    vis_new = sorted({mapping[int(x)] for x in (state.get("visited_stages") or [])
                      if int(x) in mapping})
    print(f"[stages] 域顺序调整 → stage {st_old}→{st_new}，"
          f"visited {state.get('visited_stages')}→{vis_new}")
    return {"stage": st_new, "visited_stages": vis_new}

def _parse_revise_order(raw, ctx) -> list | None:
    """校验 LLM 提交的新阶段表：过滤固定/无效参数、去重、至少 2 组。"""
    if not isinstance(raw, list):
        return None
    _pinned = set(((ctx or {}).get("fixed_params") or {}).keys())
    out, seen = [], set()
    for g in raw:
        dom = None
        if isinstance(g, dict):
            dom = str(g.get("domain") or "").strip().lower() or None
            g = g.get("params") or []
        if not isinstance(g, (list, tuple)):
            continue
        ps = [str(p) for p in g
              if str(p) in kb_params() and bounds_for(str(p))
              and str(p) not in _pinned]
        if not ps:
            continue
        key = tuple(sorted(ps))
        if key in seen:
            continue
        seen.add(key)
        out.append({"params": ps, "domain": dom} if dom else list(ps))
    return out if len(out) >= 2 else None

def _remap_visited_tables(old_tab: list, new_tab: list,
                          visited, cur_stage: int) -> tuple[list, int]:
    """按阶段签名把 visited/stage 从旧表映射到新表（缺项丢弃）。"""
    def _sig(t):
        return (str(t[0]), tuple(sorted(t[1])))

    pos = {}
    for i, t in enumerate(new_tab):
        pos.setdefault(_sig(t), []).append(i)
    used, mapping = {}, {}
    for i, t in enumerate(old_tab):
        k = _sig(t)
        j = used.get(k, 0)
        if j < len(pos.get(k, [])):
            mapping[i] = pos[k][j]
            used[k] = j + 1
    vis = sorted({mapping[int(x)] for x in (visited or [])
                  if int(x) in mapping})
    return vis, mapping.get(int(cur_stage), 0)

def _fix_merged_visited(state: dict) -> dict:
    """恢复旧断点时，把「合并组」从 visited 移除，补搜从未搜过的参数。

    判定：groups_merged=True 且阶段参数数 ≥4（plan 的普通组一般 2–3 个，
    合并组由多个扫描有效组并成）。这些组可能含 ua/ns0acc 等从未搜索的
    参数；旧版的 visited 对齐会把它们直接标成已访问（ua 停在默认
    2.5e-9，无任何 fit 记录）。
    """
    if not state.get("groups_merged"):
        return {}
    tab = effective_stages(state)
    vis = {int(x) for x in (state.get("visited_stages") or [])}
    drop = [i for i in sorted(vis) if i < len(tab) and len(tab[i][1]) >= 4]
    if not drop:
        return {}
    print("[stages] 合并组补访：" + "，".join(
        f"stage {i}（{'+'.join(tab[i][1])}）" for i in drop)
        + " → 从 visited 移除")
    return {"visited_stages": sorted(vis - set(drop))}

def _merge_effective_groups(plan: dict, scan: dict) -> dict:
    """把扫描有效的跨 stage 组合并成一个阶段（2026-10-31）。

    例：stage_order=[cgso+cgdo, cgdl+vdsatcv, ...]；
        scan 有效组 cgdo+cgdl 跨 stage0/1 → [cgso,cgdo,cgdl+vdsatcv]。
    只合并 effective 且参数分散在 ≥2 个 stage 的组；幂等。
    合并后类型统一成 list（direction 仍由 combos.json/扫描记录提供）。
    """
    raw = plan.get("stage_order") or []
    order = []
    for g in raw:
        if isinstance(g, dict):
            g = g.get("params") or []
        if isinstance(g, (list, tuple)) and g:
            order.append(list(g))
    if not order:
        return plan
    merged_any = False
    for key, rec in (scan or {}).items():
        if not isinstance(rec, dict) or not rec.get("effective"):
            continue
        gp = [p for p in (rec.get("params") or []) if bounds_for(p)]
        if len(gp) < 2:
            continue
        hit = [i for i, g in enumerate(order) if set(gp) & set(g)]
        if len(hit) < 2:
            continue
        merged = list(gp)
        for i in hit:
            for p in order[i]:
                if p not in merged:
                    merged.append(p)
        # merged 已包含 hit 组的全部参数 → 直接删除这些组（不能只删 gp，
        # 否则原组剩余参数会和 merged 重复）
        for i in reversed(hit):
            order.pop(i)
        order.insert(min(hit), merged)
        merged_any = True
        print(f"         [merge] 跨组耦合 {'+'.join(gp)} → 合并为 "
              f"{'+'.join(merged)}")
    if merged_any:
        plan["stage_order"] = order
    return plan

def _refine_params(state: AgenticState, limit: int = 6) -> list:
    """refine 阶段：按各阶段 J 的 utility（列范数）选 top-N。

    没有 J 缓存时退回全部已调参数（最多 limit 个）。
    """
    norms = {}
    for c in (state.get("jacobian_cache") or {}).values():
        for p, v in (c.get("norms") or {}).items():
            try:
                norms[p] = max(norms.get(p, 0.0), float(v or 0.0))
            except (TypeError, ValueError):
                pass
    cur = state.get("params") or {}
    cand = [p for p in cur if bounds_for(p)]
    if norms:
        cand.sort(key=lambda p: norms.get(p, 0.0), reverse=True)
    return cand[:limit]

def _curve_pts(curves, name):
    pts = (curves or {}).get(name)
    if not pts or len(pts) < 2:
        raise ValueError(f"曲线 {name!r} 不存在或点数不足")
    return pts

def curve_eval(expr, curves=None):
    """求值「曲线表达式」→ [(x, y), ...]。

    支持：
      "id_vd@vgs=0"                         直接取曲线
      {"op":"deriv","curve":...}            一阶导数（曲线→曲线）
      {"op":"range","curve":...,"from","to"} 限定区间
      {"op":"log10","curve":...}            半对数
      {"op":"smooth","curve":...,"window"}  滑动平均
    """
    if isinstance(expr, str):
        return _curve_pts(curves, expr)
    if not isinstance(expr, dict):
        raise ValueError(f"非法曲线表达式: {expr!r}")
    op = expr.get("op")
    if op == "deriv":
        pts = curve_eval(expr.get("curve"), curves)
        out = []
        for i in range(len(pts) - 1):
            (x1, y1), (x2, y2) = pts[i], pts[i + 1]
            if x2 != x1:
                out.append(((x1 + x2) / 2.0, (y2 - y1) / (x2 - x1)))
        if len(out) < 1:
            raise ValueError("导数曲线为空")
        return out
    if op == "range":
        pts = curve_eval(expr.get("curve"), curves)
        lo = float(expr.get("from", pts[0][0]))
        hi = float(expr.get("to", pts[-1][0]))
        out = [p for p in pts if lo <= p[0] <= hi]
        if len(out) < 2:
            raise ValueError(f"区间 [{lo},{hi}] 内点数不足")
        return out
    if op == "log10":
        pts = curve_eval(expr.get("curve"), curves)
        return [(x, math.log10(max(y, 1e-30))) for x, y in pts]
    if op == "smooth":
        pts = curve_eval(expr.get("curve"), curves)
        w = max(1, int(expr.get("window", 3)))
        out = []
        for i in range(len(pts)):
            a, b = max(0, i - w), min(len(pts), i + w + 1)
            out.append((pts[i][0], sum(p[1] for p in pts[a:b]) / (b - a)))
        return out
    raise ValueError(f"未知曲线操作: {op!r}")

def feature_eval(expr, curves=None, metrics=None):
    """递归求值特征表达式（对齐 SPICE `.MEASURE` 语义，白名单，不用 eval）。

    标量组合：metric / const / add / sub / mul / div / abs / neg / log10
               lt / le / gt / ge / eq        （比较返回 1.0 / 0.0）
    取数（曲线→标量）：max / min / avg / pp / rms / integral
    定位：find_at（在 x 处取值） / when（找 y 等于目标的 x）
    曲线变换写在 curve_eval 里：deriv / range / log10 / smooth
    兼容旧 op：peak_pos / peak_val / max_val / min_val / value_at / slope / drop / x_at_y
    特征模板：{"template": name, "params": {...}} 先展开成上面的 DSL
    （见 agentic_pkg/feature_templates.py；展开时校验曲线名/量程/符号）。
    """
    if not isinstance(expr, dict):
        if isinstance(expr, (int, float)):
            return float(expr)
        raise ValueError(f"非法表达式: {expr!r}")
    if "template" in expr:
        from agentic_pkg.feature_templates import expand_feature_expr
        expr = expand_feature_expr(expr, curves)
        if not isinstance(expr, dict):
            raise ValueError(f"特征模板展开结果非法: {expr!r}")

    metrics = metrics or {}
    op = expr.get("op")

    def val(node):
        return feature_eval(node, curves, metrics)

    # ── 标量组合 ──
    if op == "const":
        return float(expr["value"])
    if op == "add":
        return val(expr["a"]) + val(expr["b"])
    if op == "sub":
        return val(expr["a"]) - val(expr["b"])
    if op == "mul":
        return val(expr["a"]) * val(expr["b"])
    if op == "div":
        b = val(expr["b"])
        if b == 0:
            raise ValueError("除以 0")
        return val(expr["a"]) / b
    if op == "abs":
        return abs(val(expr["a"]))
    if op == "neg":
        return -val(expr["a"])
    if op == "log10":
        _v = val(expr["a"])
        if _v <= 0:
            raise ValueError(f"log10 输入必须为正（得到 {_v}）")
        return math.log10(_v)
    if op in ("lt", "le", "gt", "ge", "eq"):
        a, b = val(expr["a"]), val(expr["b"])
        return 1.0 if {"lt": a < b, "le": a <= b, "gt": a > b,
                       "ge": a >= b, "eq": abs(a - b) < 1e-12}[op] else 0.0

    # ── 取数（曲线 → 标量）──
    if op in ("max", "min", "avg", "pp", "rms", "integral"):
        curve_expr = expr.get("curve")
        rng = expr.get("range")
        if rng:
            curve_expr = {"op": "range", "curve": curve_expr,
                          "from": float(rng[0]), "to": float(rng[1])}
        pts = curve_eval(curve_expr, curves)
        ys = [p[1] for p in pts]
        if op == "max":
            return max(ys)
        if op == "min":
            return min(ys)
        if op == "avg":
            return sum(ys) / len(ys)
        if op == "pp":
            return max(ys) - min(ys)
        if op == "rms":
            return math.sqrt(sum(y * y for y in ys) / len(ys))
        s = 0.0
        for i in range(len(pts) - 1):
            s += (pts[i][1] + pts[i + 1][1]) * (pts[i + 1][0] - pts[i][0]) / 2.0
        return s

    # ── 定位（严格语义：越界/不可达显式报错；需要旧行为时显式 opt-in）──
    if op == "find_at":
        pts = curve_eval(expr.get("curve"), curves)
        x = float(expr["x"])
        x0, x1 = float(pts[0][0]), float(pts[-1][0])
        if not (min(x0, x1) <= x <= max(x0, x1)):
            if expr.get("clamp"):
                return _interp(pts, x)
            raise ValueError(f"find_at x={x:g} 超出曲线范围 [{x0:g}, {x1:g}]")
        return _interp(pts, x)
    if op == "when":
        pts = curve_eval(expr.get("curve"), curves)
        y_expr = expr.get("y")
        target = val(y_expr) if isinstance(y_expr, dict) else float(y_expr)
        ys = [float(p[1]) for p in pts]
        if not (min(ys) <= target <= max(ys)):
            if expr.get("fallback") == "nearest":
                return min(pts, key=lambda p: abs(p[1] - target))[0]
            raise ValueError(f"when 目标 {target:g} 不可达"
                             f"（曲线 y 范围 [{min(ys):g}, {max(ys):g}]）")
        for i in range(len(pts) - 1):
            (x1, y1), (x2, y2) = pts[i], pts[i + 1]
            if (y1 - target) * (y2 - target) <= 0 and y1 != y2:
                return x1 + (x2 - x1) * (target - y1) / (y2 - y1)
        raise ValueError(f"when 未找到 y={target:g} 的穿越点（曲线非单调？）")

    # ── 兼容旧 op ──
    if op in ("peak_pos", "peak_val", "max_val", "min_val",
              "value_at", "slope", "drop", "x_at_y"):
        pts = _curve_pts(curves, expr.get("curve"))
        ys = [p[1] for p in pts]
        if op == "peak_pos":
            return max(pts, key=lambda p: p[1])[0]
        if op in ("peak_val", "max_val"):
            return max(ys)
        if op == "min_val":
            return min(ys)
        if op == "value_at":
            return _interp(pts, float(expr["x"]))
        if op == "slope":
            x1, x2 = float(expr["x1"]), float(expr["x2"])
            return (_interp(pts, x2) - _interp(pts, x1)) / (x2 - x1) if x2 != x1 else 0.0
        if op == "drop":
            peak = max(ys)
            end = _interp(pts, float(expr.get("to", pts[-1][0])))
            return (peak - end) / peak if peak else 0.0
        if op == "x_at_y":
            target = float(expr["y"])
            for i in range(len(pts) - 1):
                y1, y2 = pts[i][1], pts[i + 1][1]
                if (y1 - target) * (y2 - target) <= 0 and y1 != y2:
                    x1, x2 = pts[i][0], pts[i + 1][0]
                    return x1 + (x2 - x1) * (target - y1) / (y2 - y1)
            raise ValueError(f"曲线 {expr.get('curve')!r} 未穿过 y={target}")

    if op in ("deriv", "range", "smooth"):
        raise ValueError(f"{op} 是曲线变换，只能出现在 curve 字段中"
                         f"（如 max({op}(C)) 或 find_at({op}(C), x)；"
                         f"也可用 slope_at_frac 模板）")
    raise ValueError(f"未知操作: {op!r}")

def _rule_ok(rule: dict, cur: float, base) -> bool:
    """判定护栏规则。四种语义覆盖常见需求。"""
    t = (rule or {}).get("type")
    if t == "max_drift":
        if base in (None, 0):
            return True
        return abs(cur - base) / abs(base) <= float(rule.get("tol", 0.15))
    if t == "range":
        return float(rule["lo"]) <= cur <= float(rule["hi"])
    if t == "lt_ratio":
        if base is None:
            raise ValueError("lt_ratio 需要 baseline，但当前取不到数据侧基线")
        return cur >= float(rule.get("r", 0.7)) * base
    if t == "gt_ratio":
        if base is None:
            raise ValueError("gt_ratio 需要 baseline，但当前取不到数据侧基线")
        return cur <= float(rule.get("r", 1.3)) * base
    raise ValueError(f"未知规则类型: {t!r}")

def eval_features_detailed(plan: dict, curves=None) -> tuple[dict, dict]:
    """同 eval_features，但额外返回失败原因：{name: 中文原因短语}。

    区分两类失败，避免把「算子用法错误」误报成「曲线不存在」：
    · ValueError 含「不存在或点数不足」→ 曲线缺失；
    · KeyError → 表达式字段/算子用法错误（如把标量塞进 curve 字段）；
    · 其它 → 求值异常。
    """
    if curves:
        curves = _drop_negative_iv(curves)
    vals, errs = {}, {}
    from agentic_pkg.measure import evaluate_feature
    for f in (plan or {}).get("features") or []:
        if not isinstance(f, dict):
            continue
        name = f.get("name")
        if not name:
            continue
        try:
            # 原子模板 / 带量纲组合 / legacy expr
            vals[name] = evaluate_feature(f, curves)
        except KeyError as e:
            vals[name] = None
            errs[name] = f"表达式非法（缺少字段 {e}）"
        except ValueError as e:
            vals[name] = None
            msg = str(e)
            errs[name] = ("曲线不存在或点数不足"
                          if "不存在或点数不足" in msg
                          else f"表达式非法（{msg}）")
        except Exception as e:
            vals[name] = None
            errs[name] = f"求值异常（{type(e).__name__}）"
    return vals, errs


def eval_features(plan: dict, curves=None) -> dict:
    """对 plan.features 里每条表达式求值 → {name: value 或 None}。"""
    return eval_features_detailed(plan, curves)[0]

def _drop_negative_iv(curves):
    """IV 域电流曲线去掉 y<0 的点（返回新 dict，不改原曲线）。

    负电流段由漏端 Igd 控制：IG 未标定时模型在正栅压会折返为负，
    数据侧也只在少数点出现。这部分属于 IG 域的职责，不参与 IV 拟合与特征。
    IG 域（Ig-Vg）的负栅流物理上应为负，必须保留。
    """
    out = {}
    for name, pts in (curves or {}).items():
        if _is_iv_current(name):
            pts = [(x, y) for x, y in pts if float(y) >= 0.0]
        out[name] = pts
    return out

def mixed_errors_by_page(model_curves, data_curves, page_map=None,
                         floor: float = 1e-30, exclude: tuple = ("cds",)) -> dict:
    """按 MeQLab 的 (RMS%+MAX%)/2 口径算逐页误差，忽略 IV 负电流段。

    RMS% = RMSE/max|y_data|、MAX% = max|m-d|/max|y_data|（与视图误差逐位一致，
    2026-11-07 实测：id_vd 0.16338919 vs 0.16338938）。
    点对中数据或模型任一侧为负（IV 域）时跳过——模型负电流来自未标定的 Igd，
    不能让它反向主导 IV 的拟合目标。exclude 与 rms_errors_by_page 一致
    （官方 DC 细项 Cap 不含 Cds，且 MeQLab Cds 视图口径不一致）。
    """
    groups = {}
    for name, dpts in (data_curves or {}).items():
        mpts = (model_curves or {}).get(name)
        if not mpts or not dpts:
            continue
        page = (page_map or {}).get(name) or _page_of_curve(name)
        g = groups.setdefault(page, [])
        _iv = _is_iv_current(name)
        for x, d in dpts:
            d, m = float(d), float(_interp(mpts, float(x)))
            if _iv and (d < 0.0 or m < 0.0):
                continue
            g.append((d, m))
    out = {}
    for page, pairs in groups.items():
        if exclude and any(str(p).lower() in str(page).lower() for p in exclude):
            continue
        if len(pairs) < 3:
            continue
        mx = max(abs(d) for d, _ in pairs)
        if mx <= floor:
            continue
        res = [m - d for d, m in pairs]
        rms = math.sqrt(sum(r * r for r in res) / len(res))
        mxr = max(abs(r) for r in res)
        out[page] = round((rms / mx + mxr / mx) / 2, 6)
    return out

def iv_pages_ignoring_neg(model_curves, per, ctx, domains=("iv", "cv")):
    """用导出曲线重算 IV/CV 页误差，返回 (per, agg)。

    - IV：负电流段忽略（模型 Igd 未标定）；
    - CV：视图误差与导出曲线同源；重算只为与 IV 统一口径（r135 查明
      「视图重算不生效」是误判，实为 agent 侧 set_param 容差跳过了扰动）。
    其它域的页保持 MeQLab 原值；没有可用曲线时返回 (per, None)。
    """
    py = mixed_errors_by_page(model_curves or {},
                              (ctx or {}).get("data_curves") or {},
                              (ctx or {}).get("curve_pages"))
    py = {p: v for p, v in py.items() if _domain_of_page(p) in domains}
    if not py:
        return per, None
    # 只替换有重算值的页；模型曲线只覆盖当前域时，其它域页保留 MeQLab 原值。
    # 旧实现按域整体删除，未重算的页被静默丢掉 → 全局误差偏乐观。
    out = {k: v for k, v in (per or {}).items() if k not in py}
    out.update(py)
    vals = [float(v) for v in out.values() if isinstance(v, (int, float))]
    return out, (sum(vals) / len(vals) if vals else None)

def page_residual_stats(model_curves, data_curves, floor: float = 1e-30) -> dict:
    """逐页残差“形态”统计（r23）：区分整体偏移 vs 正负交替。

    只算符号/形态，不与误差数值重复：
      mean_rel   带符号相对残差均值 (m-d)/max|d|（>0 表示模型偏高）
      pos_ratio  正残差占比
      zero_cross 相邻残差符号变化比例（高 = 交替）
      shape      offset_high / offset_low / alternating / mixed
      max_rel    最大相对残差
    """
    groups = {}
    for name, dpts in (data_curves or {}).items():
        mpts = (model_curves or {}).get(name)
        if not mpts or not dpts:
            continue
        page = _page_of_curve(name)
        g = groups.setdefault(page, [])
        _iv = _is_iv_current(name)
        for x, d in dpts:
            _d, _m = float(d), float(_interp(mpts, float(x)))
            if _iv and (_d < 0.0 or _m < 0.0):
                continue
            g.append((_d, _m))
    out = {}
    for page, pairs in groups.items():
        if len(pairs) < 3:
            continue
        mx = max(abs(d) for d, _ in pairs)
        if mx <= floor:
            continue
        rel = [(m - d) / mx for d, m in pairs]
        n = len(rel)
        pos = sum(1 for r in rel if r > 0) / n
        zc = (sum(1 for a, b in zip(rel, rel[1:]) if (a > 0) != (b > 0))
              / max(1, n - 1))
        # 分类：同号占绝对多数 → 整体偏移；正负接近对半且频繁翻转 → 交替；
        # 其余（偏移为主但局部翻转）→ mixed。
        if pos >= 0.85:
            shape = "offset_high"
        elif pos <= 0.15:
            shape = "offset_low"
        elif 0.4 <= pos <= 0.6 and zc >= 0.5:
            shape = "alternating"
        else:
            shape = "mixed"
        out[page] = {
            "n": n,
            "mean_rel": round(sum(rel) / n, 4),
            "max_rel": round(max(abs(r) for r in rel), 4),
            "pos_ratio": round(pos, 3),
            "zero_cross": round(zc, 3),
            "shape": shape,
        }
    return out

def log_domain_errors(model_curves, data_curves, floor: float = 1e-12) -> dict:
    """对数域的逐曲线误差：RMSE(log10 y) / max|log10 y_data|。

    官方 DC 细项要求 Ids-Vgs 同时覆盖线性与对数坐标。实测 MeQLab 的
    `get_view_group_error` 只在线性域算（加 prop_string=logy 返回值完全不变），
    所以对数误差只能在 Python 侧用导出的曲线计算。
    底噪点（|Id| < floor）不参与：相对误差在那里没有意义。

    r58：同时覆盖 IG（栅电流跨 9 个数量级，线性误差只反映大电流点）。
    """
    out = {}
    for name, dpts in (data_curves or {}).items():
        _ln = str(name).lower()
        if "id" not in _ln and not _ln.startswith("ig"):
            continue
        mpts = (model_curves or {}).get(name)
        if not mpts:
            continue
        dm = {round(float(x), 6): float(y) for x, y in dpts}
        mm = {round(float(x), 6): float(y) for x, y in mpts}
        _iv = _is_iv_current(name)
        xs = [x for x in sorted(set(dm) & set(mm))
              if abs(dm[x]) > floor and abs(mm.get(x, 0.0)) > floor
              and not (_iv and (dm[x] < 0 or mm[x] < 0))]
        if len(xs) < 3:
            continue
        res = [math.log10(abs(mm[x])) - math.log10(abs(dm[x])) for x in xs]
        denom = max(abs(math.log10(abs(dm[x]))) for x in xs) or 1.0
        rmse = math.sqrt(sum(r * r for r in res) / len(res))
        out[name] = round(rmse / denom, 4)
    return out

def log_curve_errors(model_curves, data_curves, prefixes=("Ig",),
                     floor: float = 1e-12) -> dict:
    """r57：指定前缀曲线的对数域误差 RMSE(log10|y|)/max|log10|y_data||。

    用于 IG（Ig-Vgs 跨 9 个数量级，线性 (RMS+MAX)/2 会被少数大电流点主导）。
    底噪点（|data| 或 |model| < floor）不参与。
    """
    out = {}
    for name, dpts in (data_curves or {}).items():
        if not any(str(name).startswith(p) for p in prefixes):
            continue
        mpts = (model_curves or {}).get(name)
        if not mpts:
            continue
        dm = {round(float(x), 9): float(y) for x, y in dpts}
        mm = {round(float(x), 9): float(y) for x, y in mpts}
        xs = [x for x in sorted(set(dm) & set(mm))
              if abs(dm[x]) > floor and abs(mm.get(x, 0.0)) > floor]
        if len(xs) < 3:
            continue
        res = [math.log10(abs(mm[x])) - math.log10(abs(dm[x])) for x in xs]
        denom = max(abs(math.log10(abs(dm[x]))) for x in xs) or 1.0
        out[name] = round(math.sqrt(sum(r * r for r in res) / len(res)) / denom, 4)
    return out

def log_metrics_split(model_curves, data_curves, vth=None, span=None,
                      over=None) -> dict:
    """r151：分段对数指标（附加诊断，不参与线性评分）。

    r167/r172：亚阈段按「页的 x 轴 + Vth」定位，不再写死电压区间：
    - x=Vgs 的 Id-Vg 曲线取 `[Vth-span, Vth+over]`（严格段到 Vth）；
    - x=Vds 的 Id-Vd 曲线（`id_vd@vgs=*`）若固定 Vgs < Vth，整条纳入
      （整条都处于亚阈/关断区；底噪由 floor 排除）；
    - Vth 来自数据恒流法阈值或当前 voff；无 Vth 时回退旧区间；
    - 亚阈对数按数据驱动 floor 排除底噪点（`sub_id_floor` 为下限）；
    - IG：排除 |y|<ig_log_floor 与过零邻点（对数无意义）。
    """
    sub_lo = float(cfg("search", "subthreshold_lo", default=-3.5))
    sub_hi = float(cfg("search", "subthreshold_hi", default=-2.5))
    _span = float(span if span is not None
                  else cfg("search", "subthreshold_span", default=1.0))
    _over = float(over if over is not None
                  else cfg("search", "subthreshold_over", default=0.3))
    _vth = None
    try:
        if vth is not None:
            _vth = float(vth)
    except (TypeError, ValueError):
        _vth = None

    def _sub_range(strict: bool = False):
        """严格段 [Vth-span, Vth]；拟合段再向 Vth 以上延伸 over（过渡段）。"""
        if _vth is not None:
            return _vth - _span, (_vth if strict else _vth + _over)
        return sub_lo, sub_hi
    ig_floor = float(cfg("search", "ig_log_floor", default=1e-11))
    _cfg_floor = float(cfg("search", "sub_id_floor", default=0.0))
    out = {"sub_valid": {}, "sub_strict": {}, "sub_floor": {},
           "ig": {}, "summary": {}}

    def _noise_floor(dm, xs, lo=None):
        """数据驱动的 Id 底噪（亚阈对数不能用底噪点）。

        - Id-Vg 有明确底噪区（x < lo）→ 3×中位数（平台估计）；
        - Id-Vd / 无平台 → 1.5×最小值，只排除最低端接近底噪的点，
          避免把整条上升曲线都截掉；
        - 与 config 下限取 max。
        """
        vals = sorted(abs(dm[x]) for x in xs)
        if not vals:
            return _cfg_floor
        if lo is not None:
            base = [abs(dm[x]) for x in xs if x < lo]
            if len(base) >= 3:
                base.sort()
                return max(_cfg_floor, 3.0 * base[len(base) // 2])
        return max(_cfg_floor, 1.5 * vals[0])

    def _err(xs, dm, mm, floor: float = 0.0):
        res, den = [], 1e-30
        for x in xs:
            d, m = abs(dm[x]), abs(mm.get(x, 0.0))
            # floor 只过滤数据侧底噪；模型低于 floor 仍要计入对数误差，
            # 否则模型亚阈电流偏小 4–5 decade 时会把整段点排除（sub_valid 空）。
            if d <= floor or d <= 0 or m <= 0:
                continue
            res.append(math.log10(m) - math.log10(d))
            den = max(den, abs(math.log10(d)))
        if not res:
            return None
        rms = math.sqrt(sum(r * r for r in res) / len(res)) / den * 100
        return round(rms, 1), round(max(abs(r) for r in res) / den * 100, 1)

    for k, dpts in (data_curves or {}).items():
        mpts = (model_curves or {}).get(k)
        if not mpts or not dpts:
            continue
        dm = {round(float(x), 6): float(y) for x, y in dpts}
        mm = {round(float(x), 6): float(y) for x, y in mpts}
        xs = sorted(set(dm) & set(mm))
        if len(xs) < 3:
            continue
        kl = str(k).lower()
        if kl.startswith("ig"):
            keep = []
            for i, x in enumerate(xs):
                y = dm[x]
                if abs(y) < ig_floor:
                    continue
                prev = dm[xs[i - 1]] if i > 0 else y
                nxt = dm[xs[i + 1]] if i + 1 < len(xs) else y
                if prev * y < 0 or nxt * y < 0:
                    continue
                keep.append(x)
            r = _err(keep, dm, mm)
            if r:
                out["ig"][k] = r
        elif k.startswith(("Id@", "id_vg@", "Id_Vg")):
            lo, hi = _sub_range()
            _fl = _noise_floor(dm, xs, lo)
            r = _err([x for x in xs if lo <= x <= hi], dm, mm, _fl)
            if r:
                out["sub_valid"][k] = r
            lo_s, hi_s = _sub_range(strict=True)
            r = _err([x for x in xs if lo_s <= x <= hi_s], dm, mm, _fl)
            if r:
                out["sub_strict"][k] = r
            r = _err([x for x in xs if x < lo], dm, mm)
            if r:
                out["sub_floor"][k] = r
        elif k.startswith("id_vd@"):
            # 负 Vgs 的 Id-Vd：整条曲线都处于亚阈/关断区，
            # 不存在“Vgs 亚阈段”，整条纳入（floor 过滤底噪）。
            m = re.search(r"vgs=([-\d.]+)", k)
            if m and _vth is not None and float(m.group(1)) < _vth:
                _fl = _noise_floor(dm, xs)
                r = _err(xs, dm, mm, _fl)
                if r:
                    out["sub_valid"][k] = r
                    out["sub_strict"][k] = r

    def _avg(d):
        v = [x[0] for x in d.values()]
        return round(sum(v) / len(v), 1) if v else None

    out["summary"] = {
        "sub_valid_rms": _avg(out["sub_valid"]),
        "sub_strict_rms": _avg(out["sub_strict"]),
        "sub_floor_rms": _avg(out["sub_floor"]),
        "ig_rms": _avg(out["ig"]),
        "n_sub": len(out["sub_valid"]), "n_ig": len(out["ig"]),
        "sub_range": list(_sub_range()),
    }
    return out

def cds_errors(model_curves, data_curves, floor: float = 1e-15) -> dict:
    """Cds 误差（Python 侧，绕开 MeQLab 的 Cds 视图）。

    实测：MeQLab 的 Cds 视图把模型值算成 nF 级（默认卡也如此），
    不可用于评估；而 `save_sim_result` 导出的模型 Cds 是 pF 级、正常。
    ASM-HEMT 的 Cds = −∂Qd/∂Vs（负），S→Y 反解的数据为正 → 比较前取 |·|，
    只比幅值（符号约定见 CHARTER §2.6.2）。
    归一化到数据侧 |Cds| 的最大值。
    """
    out = {}
    for name, dpts in (data_curves or {}).items():
        if "cds" not in str(name).lower():
            continue
        mpts = (model_curves or {}).get(name)
        if not mpts:
            continue
        dm = {round(float(x), 6): float(y) for x, y in dpts}
        mm = {round(float(x), 6): float(y) for x, y in mpts}
        xs = [x for x in sorted(set(dm) & set(mm))
              if abs(dm[x]) > floor and abs(mm.get(x, 0.0)) > floor]
        if not xs:
            continue
        denom = max(abs(dm[x]) for x in xs) or 1.0
        rmse = math.sqrt(sum((abs(dm[x]) - abs(mm[x])) ** 2 for x in xs) / len(xs))
        out[name] = round(rmse / denom, 4)
    return out

def derivative_errors(model_curves, data_curves, floor: float = 1e-12) -> dict:
    """一阶导数误差：Id-Vg 曲线 → gm=dId/dVg，Id-Vd 曲线 → gds=dId/dVd。

    官方 DC 细项含 gm-Vgs 与 gds-Vds。MeQLab 没有现成的导数视图，
    这里对导出的曲线做中心/前向差分，比较模型与数据的导数形状。
    归一化到数据侧导数的最大值；只统计两端电流都高于 floor 的区间。
    """
    out = {}
    for name, dpts in (data_curves or {}).items():
        _n = str(name).lower()
        if "id" not in _n and not _n.startswith("ig"):
            continue
        mpts = (model_curves or {}).get(name)
        if not mpts:
            continue
        dm = {round(float(x), 6): float(y) for x, y in dpts}
        mm = {round(float(x), 6): float(y) for x, y in mpts}
        xs = [x for x in sorted(set(dm) & set(mm))
              if abs(dm[x]) > floor and abs(mm.get(x, 0.0)) > floor]
        if len(xs) < 4:
            continue
        gd, gm = [], []
        for i in range(len(xs) - 1):
            dx = xs[i + 1] - xs[i]
            if dx <= 0:
                continue
            gd.append((dm[xs[i + 1]] - dm[xs[i]]) / dx)
            gm.append((mm[xs[i + 1]] - mm[xs[i]]) / dx)
        if not gd:
            continue
        denom = max(abs(v) for v in gd) or 1.0
        rmse = math.sqrt(sum((a - b) ** 2 for a, b in zip(gd, gm)) / len(gd))
        out[name] = round(rmse / denom, 4)
    return out

def param_sanity_report(plan, params, ratio_tol: float = 5.0) -> list:
    """交付前参数合理性：最终值 vs plan 的数据反推 nominal。

    官方没有给参数区间表（Q1），这里用 plan 依据数据估出的 nominal 作参照：
    偏离超过 ratio_tol 倍即报警。多解是允许的，所以只报告、不直接判死。
    """
    issues = []
    for it in (plan or {}).get("param_bounds") or []:
        if not isinstance(it, dict):
            continue
        p, nom = it.get("param"), it.get("nominal")
        v = (params or {}).get(p)
        if not isinstance(nom, (int, float)) or not isinstance(v, (int, float)):
            continue
        if abs(float(nom)) < 1e-30:
            continue
        r = abs(float(v) / float(nom))
        if r > ratio_tol or r < 1.0 / ratio_tol:
            issues.append({"param": p, "value": round(float(v), 6),
                           "nominal": float(nom), "ratio": round(r, 3)})
    return issues

def curve_coverage(data_curves, model_curves) -> dict:
    """数据侧有、模型侧没有的曲线。

    特征求值为 None 时，LLM 只能看到「空值」，看不到「为什么空」。
    这里把差集显式列出来：模型没仿真的曲线，依赖它的特征必然求不出来。
    """
    dk = set((data_curves or {}).keys())
    mk = set((model_curves or {}).keys())
    missing = sorted(dk - mk)
    return {"n_data": len(dk), "n_model": len(mk),
            "n_missing": len(missing),
            "missing": missing[:40],
            "truncated": len(missing) > 40}

_SUBTH_CFG = None

def _subth_config() -> dict:
    """读取 knowledge/subthreshold.json（关键词与机制标签），代码不写死。"""
    global _SUBTH_CFG
    if _SUBTH_CFG is None:
        try:
            p = (_MOD_DIR
                 / "knowledge" / "subthreshold.json")
            _SUBTH_CFG = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            _SUBTH_CFG = {}
    return _SUBTH_CFG

def _subth_params(plan: dict) -> set:
    """推导「亚阈相关」参数集合（名称/关键词来自知识库，不写死）。

    1) plan 特征映射：特征名含 `subthreshold.json.feature_keywords`；
    2) 知识库兜底：`equations.json` 的 mechanism 属于
       `subthreshold.json.param_mechanisms`（voff/nfactor/cdscd/eta0/vdscale）；
    3) 只保留 bounds 合法的参数。
    """
    cfgd = _subth_config()
    kws = [str(x).lower() for x in (cfgd.get("feature_keywords") or [])]
    out = set()
    p = plan or {}
    for it in p.get("feature_to_param") or []:
        if isinstance(it, dict):
            n = str(it.get("feature") or "").lower()
            if kws and any(k in n for k in kws):
                out.update(str(x) for x in (it.get("params") or []))
    for f in p.get("features") or []:
        if isinstance(f, dict):
            n = str(f.get("name") or "").lower()
            if kws and any(k in n for k in kws):
                out.update(str(x) for x in (f.get("params") or []))
    mech = {str(x).lower() for x in (cfgd.get("param_mechanisms") or [])}
    if mech:
        for pn, items in (_equations_doc() or {}).items():
            for it in items or []:
                # 机制标签在 equations.json 的 `id` 字段
                # （threshold/subthreshold/ss_vds/dibl/dibl_scale）；
                # `mechanism` 是中文描述，仅作兜底关键词。
                _tag = str((it or {}).get("id") or "").lower()
                if _tag in mech:
                    out.add(str(pn))
                    break
    return {x for x in out if bounds_for(x)}

def _vth_estimate(state: dict) -> float | None:
    """亚阈段 Vth 估计：优先 plan 的阈值特征（数据侧值），回退当前 voff。

    阈值特征由 `knowledge/subthreshold.json.vth_keywords` 识别，
    不写死具体特征名（如 vth_cc_low_vds）。
    """
    cfgd = _subth_config()
    kws = [str(x).lower() for x in (cfgd.get("feature_keywords") or [])]
    vkws = [str(x).lower() for x in (cfgd.get("vth_keywords") or [])]
    fb = state.get("feature_baseline") or {}
    plan = state.get("plan") or {}
    items = (list(plan.get("feature_to_param") or [])
             + list(plan.get("features") or []))
    cands = []
    for it in items:
        if not isinstance(it, dict):
            continue
        n = str(it.get("feature") or it.get("name") or "")
        if not n or n not in fb:
            continue
        if kws and not any(k in n.lower() for k in kws):
            continue
        v = fb.get(n)
        if isinstance(v, (int, float)):
            cands.append((n, float(v)))
    for n, v in cands:
        if any(k in n.lower() for k in vkws):
            return v
    if cands:
        return cands[0][1]
    v = (state.get("params") or {}).get("voff")
    return float(v) if isinstance(v, (int, float)) else None

def eval_objective(plan: dict, err, feature_vals: dict,
                   log_sub: float | None = None,
                   point_params=None,
                   subth_mode: bool | None = None) -> float:
    """目标函数：err_weight×err + Σ weight×min(1, |特征−目标|/目标)。

    全部来自 plan：
      objective.err_weight
      objective.terms[].feature / target / weight

    r165：亚阈对数项（可选）。`log_sub` 是亚阈有效段的 log-RMS（已归一化
    0–1，底噪段不计）；只有当前调整的参数与 plan 的亚阈特征参数有交集时
    才启用（见 `_subth_params`），避免在非阈值阶段引入无关梯度。
    """
    obj = (plan or {}).get("objective") or {}
    e = err if err is not None else 9.9
    # 形状项 = 0.5×加权平均 + 0.5×最差项（r15）。
    # 原来只有加权平均：单个特征崩坏（如 cgd_ratio 5.2→1.0，dev=0.8）会被
    # 其他接近目标的特征稀释（平均后仅 0.06），压不过 err 的恶化，于是
    # “退化点”被接受。加最差项后任一特征崩坏都会直接抬高 loss。
    num = den = 0.0
    devs = []
    for t in obj.get("terms") or []:
        if not isinstance(t, dict):
            continue
        v = (feature_vals or {}).get(t.get("feature"))
        if v is None:
            continue
        tgt = t.get("target")
        if not isinstance(tgt, (int, float)) or tgt == 0:
            continue
        w = float(t.get("weight", 1.0))
        # 旧 min(1.0, ratio) 让所有 >100% 的偏差饱和为 1，Ron/knee/SS/
        # ndc 等 35–69% 的偏差在 shape 项里没有梯度（loss 长期卡在 0.8）。
        # 放宽到 2 倍再归一化：0–200% 保持线性，>200% 才饱和。
        dev = min(2.0, abs(v - tgt) / abs(tgt)) / 2.0
        num += w * dev
        den += w
        devs.append(dev)
    mean = (num / den) if den > 0 else 0.0
    worst = max(devs) if devs else 0.0
    shape_term = 0.5 * mean + 0.5 * worst
    # err 是官方评分口径，必须主导 loss；特征项只做弱正则/方向引导。
    # 等权时（旧行为）CV 实测出现过「特征改善 0.5 抵消 err +28%」：
    # cgdl 试探 loss 1.0058→0.9260 但 err 0.3219→0.4108，被宽松接受带偏。
    _sw = float(cfg("search", "shape_weight", default=0.3))
    base = float(obj.get("err_weight", 1.0)) * e + _sw * shape_term
    _subth = _subth_params(plan)
    # r169：口径必须按 stage 统一。旧实现用 point_params（当前候选动了
    # 哪些参数）判断，同一 stage 内动 voff 与动 u0 会切换两套 loss，
    # 候选之间不可比。subth_mode 由调用方按 stage_params∩_subth 给定；
    # 兼容旧调用时才回退 point_params。
    if subth_mode is None:
        _in_subth = bool(_subth and point_params
                         and (set(point_params) & _subth))
    else:
        _in_subth = bool(subth_mode and _subth)
    if log_sub is not None and _in_subth:
        # 不饱和：100% → 1.0、1000% → 5.0，保留梯度。
        _ls = min(5.0, max(0.0, float(log_sub)))
        if cfg("search", "subth_stage_mode", default=True):
            # 亚阈攻关模式：err 权重不低于 0.5，避免为亚阈把线性整体拉坏。
            _ew = float(cfg("search", "subth_err_weight", default=0.7))
            _lw = float(cfg("search", "subth_log_weight", default=0.5))
            return _ew * e + _lw * _ls + 0.5 * _sw * shape_term
        _wlog = float(cfg("search", "sub_log_weight", default=0.2))
        base += _wlog * _ls
    return base

_GUARD_WARNED: set = set()

def _warn_inconsistent(name: str, rule: dict):
    """自相矛盾护栏只提醒一次，避免每次候选评估都刷屏。"""
    key = (str(name), json.dumps(rule, sort_keys=True, default=str))
    if key in _GUARD_WARNED:
        return
    _GUARD_WARNED.add(key)
    print(f"         ⚠️ 护栏自相矛盾（已忽略）：{name} rule={rule} "
          f"—— 该规则会把数据基线自身判为违反")

def eval_guardrails(plan: dict, model_curves=None, data_curves=None) -> list:
    """对 plan.guardrails 逐条求值。

    优先按 feature 名引用（expr 在 plan.features 里定义一次）；
    也兼容旧写法：护栏自己带 expr。
    同一条 expr 在数据侧和模型侧各求一次 → current / baseline。
    求值失败标记 unevaluated，不阻塞流程。
    """
    model_vals = eval_features(plan, model_curves)
    data_vals = eval_features(plan, data_curves)
    # 护栏/特征同样忽略 IV 负电流段（含模型侧：IG 未标定时模型会折返为负）
    if model_curves:
        model_curves = _drop_negative_iv(model_curves)
    if data_curves:
        data_curves = _drop_negative_iv(data_curves)
    out = []
    for g in (plan or {}).get("guardrails") or []:
        if not isinstance(g, dict):
            continue
        fname = g.get("feature") or g.get("name")
        rule, expr = g.get("rule"), g.get("expr")
        item = {"name": fname,
                "severity": g.get("severity", "hard"),
                "weight": float(g.get("weight", 1.0)),
                # 判据类型/阈值与理由：decide 需要它们判断 violated 的严重程度，
                # 否则只看到 status、不知道是漂移超限还是区间越界。
                "rule": rule,
                "why": str(g.get("why") or "")[:80]}
        if not isinstance(rule, dict):
            out.append({**item, "status": "unevaluated", "reason": "缺少 rule"})
            continue
        try:
            if isinstance(expr, dict):
                cur = feature_eval(expr, model_curves, {})
                base = g.get("baseline")
                if base is None:
                    base = feature_eval(expr, data_curves, {})
            else:
                cur = model_vals.get(fname)
                base = g.get("baseline")
                if base is None:
                    base = data_vals.get(fname)
            if cur is None:
                out.append({**item, "status": "unevaluated",
                            "reason": f"特征 {fname!r} 在模型侧求值失败"})
                continue
            # r20：规则自洽性——数据基线自身必须能通过这条规则。
            # 典型错法（内部实验）：cgd_ratio 基线 5.18，却写成 gt_ratio r=0.6
            # （= cur ≤ 0.6×基线 = 3.11）——规则把数据判违规，搜索永远到不了数据。
            # 这类规则与目标矛盾（任何模型都不可能既满足规则又逼近基线），直接忽略。
            if isinstance(base, (int, float)):
                try:
                    _self_ok = _rule_ok(rule, float(base), base)
                except Exception:
                    _self_ok = True
                if not _self_ok:
                    out.append({**item,
                                "current": round(cur, 6),
                                "baseline": round(float(base), 6),
                                "status": "inconsistent",
                                "reason": (f"规则把数据基线判为违反：type={rule.get('type')} "
                                           f"r={rule.get('r', rule.get('tol'))}")})
                    _warn_inconsistent(item.get("name") or "", rule)
                    continue
            ok = _rule_ok(rule, cur, base)
            out.append({**item, "current": round(cur, 6),
                        "baseline": None if base is None else round(float(base), 6),
                        "ok": ok, "status": "pass" if ok else "violated"})
        except Exception as e:
            out.append({**item, "status": "unevaluated",
                        "reason": f"{type(e).__name__}: {e}"})
    return out

def _verdict(prev_err, cur_err, tol: float | None = None) -> str:
    """由代码判定上一轮决策的效果 —— 不让 LLM 给自己打分。"""
    if prev_err is None or cur_err is None:
        return "unknown"
    tol = float(cfg("memory", "flat_tol", default=0.01)) if tol is None else tol
    d = (cur_err - prev_err) / max(abs(prev_err), 1e-9)
    if d < -tol:
        return "improved"
    if d > tol:
        return "worse"
    return "flat"

def _read_xlsx_sheets(path) -> dict:
    """解析 xlsx → {sheet_name: [[cell, ...], ...]}，不依赖 openpyxl。"""
    import zipfile
    import xml.etree.ElementTree as ET

    M = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"

    z = zipfile.ZipFile(path)
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        root = ET.fromstring(z.read("xl/sharedStrings.xml"))
        for si in root.findall(f"{M}si"):
            shared.append("".join(t.text or "" for t in si.iter(f"{M}t")))

    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    rid2t = {r.get("Id"): r.get("Target") for r in rels}

    sheets = {}
    node = wb.find(f"{M}sheets")
    for sh in (node if node is not None else []):
        name = sh.get("name")
        tgt = rid2t.get(sh.get(f"{R}id"), "")
        if not tgt.startswith("xl/"):
            tgt = "xl/" + tgt.lstrip("/")
        try:
            root = ET.fromstring(z.read(tgt))
        except Exception:
            continue
        rows = []
        for row in root.iter(f"{M}row"):
            cells = []
            for c in row.findall(f"{M}c"):
                t = c.get("t")
                v = c.find(f"{M}v")
                if t == "s" and v is not None and v.text is not None:
                    cells.append(shared[int(v.text)])
                elif t == "inlineStr":
                    isel = c.find(f"{M}is")
                    cells.append("".join(x.text or "" for x in isel.iter(f"{M}t"))
                                 if isel is not None else "")
                else:
                    cells.append(v.text if v is not None else "")
            rows.append(cells)
        sheets[name] = rows
    return sheets

def parse_qa_xlsx(path) -> dict:
    """按 sheet 结构解析 QA 报告，保留 Sweep / Spec / ErrMonitor 的分区信息。

    旧实现只抓 sharedStrings 里所有 "x.xx%" 再取前 20 个，和报告结构没有对应关系。
    现在记录每条百分比所属的 sheet 和段标题，并单独提取 ErrMonitor 的指标值。
    """
    try:
        sheets = _read_xlsx_sheets(path)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}

    algo_names = {"none", "kink", "mono", "ascend", "descend", "concavitycheck",
                  "convexity", "cross", "smooth", "bound", "rms"}
    # 支持科学计数法（Cds 误差常以 5.69e+03% 形式出现），否则会被静默漏掉
    pct_re = re.compile(r"^[\d.eE+-]+%$")
    metric_re = re.compile(r"^[a-z][a-z0-9_]*\(.*\)$")

    report = {"sheets": list(sheets), "sheet_kinds": {}, "sections": [],
              "percentages": [], "algorithms": [], "monitor": [],
              "summary_pcts": [], "rms_pcts": [], "max_pcts": [],
              "worst_pct": None}

    for name, rows in sheets.items():
        # sheet 类型看内容而不是 sheet 名（样例里叫 Sheet3，内容是 d1(ErrMonitor)）
        first = next((str(r[0]).strip() for r in rows
                      if r and str(r[0]).strip()), "")
        kind = ("ErrMonitor" if "ErrMonitor" in first else
                "VbSpec" if "VbSpec" in first else
                "Spec" if "(Spec)" in first else
                "Sweep" if "Sweep" in first else "Other")
        report["sheet_kinds"][name] = kind

        section = None
        expect_summary_row = False
        _sum_cols = {}          # 表头里 RMS/MAX 的列索引
        for idx, cells in enumerate(rows):
            if not cells:
                continue
            head = str(cells[0] or "").strip()

            if "QA Summary" in head:
                section = head
                report["sections"].append({"sheet": name, "title": head})
                expect_summary_row = False
                continue

            # Summary 表头行（含 RMS / MAX）→ 紧跟的下一行才是判据数据
            if any(str(c).strip().upper() in {"RMS", "MAX"} for c in cells):
                _sum_cols = {str(c).strip().upper(): i
                             for i, c in enumerate(cells)
                             if str(c).strip().upper() in {"RMS", "MAX"}}
                expect_summary_row = True
                continue

            if expect_summary_row:
                # 按列名分拣 RMS / MAX：官方 Curve_RMSE_normalized 取 RMS%，
                # error=(RMS+MAX)/2，两者不能混。
                _row_rms = None
                for lab, ci in (_sum_cols or {}).items():
                    if ci < len(cells):
                        s = str(cells[ci] or "").strip()
                        if pct_re.match(s):
                            try:
                                _v = float(s.rstrip("%"))
                            except ValueError:
                                continue
                            report["summary_pcts"].append(_v)
                            report["rms_pcts" if lab == "RMS" else "max_pcts"].append(_v)
                            if lab == "RMS":
                                _row_rms = _v
                # 带段标题（页名）的 RMS 条目：官方评分不含 Cds，需按页过滤
                if _row_rms is not None:
                    report.setdefault("rms_entries", []).append(
                        {"section": section or "", "rms": _row_rms})
                for c in cells:
                    s = str(c or "").strip()
                    if pct_re.match(s):
                        report["percentages"].append(
                            {"sheet": name, "kind": kind,
                             "section": section, "value": s})
                expect_summary_row = False
                continue

            for c in cells:
                s = str(c or "").strip()
                if s.lower() in algo_names:
                    report["algorithms"].append(s.lower())

            # ErrMonitor 结构：
            #   行 N   : A=指标名(vtgm(V))  B=列头(W=1.200um)
            #   行 N+1 : A=行头(L=0.1500um) B=数值(-1.8512)
            if kind == "ErrMonitor" and head and metric_re.match(head.lower()):
                vals = []
                if idx + 1 < len(rows):
                    vals = [str(c).strip() for c in rows[idx + 1][1:] if str(c).strip()]
                if vals:
                    report["monitor"].append(
                        {"sheet": name, "metric": head, "values": vals})

    report["worst_pct"] = max(report["summary_pcts"]) if report["summary_pcts"] else None
    report["algorithms"] = sorted(set(report["algorithms"]))
    return report
