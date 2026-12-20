# -*- coding: utf-8 -*-
"""节点：init / fit / check（含 llm_pick_subset；从 agentic_gan.py 拆出，行为不变）。"""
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
import agentic_pkg.core as _core_mod
from agentic_pkg.core import *  # noqa: F401,F403
from agentic_pkg.knowledge import (
    kb_params, param_catalog_for_llm, _load_combo_doc, load_combos,
    _coupling_hint_text, _families_from_facts, reference_order, _domain_of_stage, DOMAIN_PARAMS, _domain_of_params)
from agentic_pkg.state import AgenticState, AgenticContext
from agentic_pkg.prompts import (
    DECIDE_METRIC_HINT, PLAN_PROMPT, PICK_PROMPT, DECIDE_PROMPT)

from langchain_anthropic import ChatAnthropic
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

sys.stdout.reconfigure(encoding="utf-8")


async def init_node(state: AgenticState, runtime: Runtime) -> dict:
    """Phase 2：初值辨识（按规程表，从数据反推）。"""
    ctx = runtime.context
    mcp: McpClient = ctx["mcp"]
    # 恢复运行（可选）：完整 state 已包含参数/stage/历史，
    # 不再重算初值；prepare 负责把参数重新写进模型（state.params 已恢复）。
    if state.get("resumed"):
        # 域顺序可能已调整（IG 后移），旧断点的 stage/visited 是旧索引
        # → 按阶段签名迁移；顺序未变时返回空 dict，无副作用。
        _remap = _remap_stage_indices(state)
        if _remap:
            state = {**state, **_remap}
        # 合并组可能含从未搜索的参数（ua/ns0acc），恢复时移出 visited
        # 让它被补搜一次；没有合并组时返回空 dict。
        _fix = _fix_merged_visited(state)
        _remap = {**_remap, **_fix}
        if not _quiet_mode():
            print("[init  ] 沿用已恢复的参数（跳过初值辨识）")
        return _remap
    if not _quiet_mode():
        print("[init  ] Phase 2 · 初值辨识")
    # r48：初模阶段只仿本域——候选初值/误差都用主源域评估，
    # 不提前仿真 CV/S（与 ABCD 的 A/B 单域初模一致）。
    _main_dom = ((ctx.get("source_domains") or {}).get(ctx.get("source") or "")
                 or "iv")
    # r83：IG 独立域；初模评估沿用 health 的口径（主域 + ig），保证候选可比。
    _eval_doms = _init_eval_domains(ctx, _main_dom)
    print(f"         初模域（主域{' + ig' if 'ig' in _eval_doms else ''}）："
          f"{sorted(_eval_doms)}")
    kb = kb_params()

    # voff：按 SOP「多方法取 ±2σ」——所有 Id-Vg 页 × 0.1/0.5/1.0 mA/mm。
    # 单方法单页给出的值没有误差带，搜索会把它当自由变量挪走（实测漂 1.3V 无人报警）。
    # 兜底值取模型卡默认值，不写死数字。
    voff_est = float((kb.get("voff") or {}).get("default") or -2.0)
    # W 口径统一为总宽（单指宽 × nf）。恒流法按 0.1/0.5/1.0 mA/mm 取阈值，
    # mA/mm 的分母是**总栅宽**；旧代码用单指宽 200µm → 目标电流小 6 倍，
    # voff 被反推到更负（例如 -3.14，而数据恒流阈值约 -2.95）。
    _w_um0 = 1200.0
    _dims0 = ((state.get("dataset_profile") or {}).get("dimensions") or {})
    _w0 = _dims0.get("w")
    _nf0 = _dims0.get("nf")
    if isinstance(_w0, list) and _w0:
        _nf_v = float(_nf0[0]) if isinstance(_nf0, list) and _nf0 else 1.0
        _w_um0 = float(_w0[0]) * max(_nf_v, 1.0)
    _vmm = _voff_multi_method(state.get("data_curves") or {}, _w_um0)
    if _vmm:
        print(f"         voff 恒流法宽度口径：W_tot={_w_um0:g}µm"
              f"（0.1/0.5/1.0 mA/mm × W_tot）")
    if _vmm:
        voff_est = _vmm["median"]
        print(f"         voff 辨识（多方法 {_vmm['n']} 次测量）→ 中位数 {_vmm['median']:.3f} V，"
              f"σ={_vmm['sigma']:.3f} V（2σ 容差 ±{2*_vmm['sigma']:.3f} V）")
    else:
        # 兜底：单方法（只在多方法不可用时跑）
        print("         voff 多方法辨识不可用（Id-Vg 页不足），退到单方法")
        try:
            rows = []
            hdr = None
            for line in open(ctx["data_path"], encoding="utf-8", errors="ignore"):
                t = line.strip()
                if t.startswith("{group=Id_Vg") and "vds=1" in t:
                    hdr = t; rows = []; continue
                if t.startswith("{group=") and hdr and "vds=1" not in t:
                    break
                if hdr and re.match(r"^[-\d.eE+]", t):
                    parts = t.split()
                    if len(parts) >= 2:
                        rows.append((float(parts[0]), float(parts[1])))
            target = 0.1e-3 * _w_um0 / 1000.0   # 0.1 mA/mm × w
            for (v1, i1), (v2, i2) in zip(rows, rows[1:]):
                if (i1 - target) * (i2 - target) <= 0 and i2 != i1:
                    voff_est = v1 + (target - i1) * (v2 - v1) / (i2 - i1)
                    break
            print(f"         voff 辨识（恒流 0.1mA/mm）→ {voff_est:.3f}")
        except Exception as e:
            print(f"         ⚠️ voff 辨识失败，用经验值：{e}")

    # ⭐ 纯 CV 数据：没有 Id-Vg，voff 会一直停在默认 −2（CHARTER §2.7 A3）。
    # Cgs 台阶中点 ≈ Vth；CV 无 DIBL 信息、eta0 默认 ~1e-9，所以 voff ≈ Vth。
    _cv = state.get("data_curves") or {}
    _has_idvg = any(str(k).startswith("Id@vds=") for k in _cv)
    if not _has_idvg:
        _cgs_mid = _cgs_step_mid(_cv)
        if _cgs_mid is not None:
            voff_est = _cgs_mid
            print(f"         voff 辨识（CV Cgs 台阶中点）→ {_cgs_mid:.3f} V")

    # 初值有多个来源，谁也不比谁权威：
    #   A 模型卡默认值（all.json 的 default）
    #   B plan 在规划阶段依数据估出的典型值（nominal）
    #   C 从曲线反推的量级 + 0 值参数的区间中点兜底
    # 以前 C 无条件覆盖 A，一次错误的赋值就把全页误差从 0.82% 推到 66.5%
    # （cgdl 取区间中点 2.5e-13，与 Cgd 数据 1.3e-13 同量级直接叠加）。
    # 现在三个都作候选，由实测误差裁决 —— 不比基线好就不采用。
    CORE = ["voff", "nfactor", "eta0", "vdscale", "u0", "ua",
            "vsat", "rsc", "rdc", "rth0", "ute",
            "cgso", "cgdo", "cdso", "cgdl", "vdsatcv"]
    # r72：数据含 IG 页时把栅二极管参数并入初值候选。r57 已把 IG 归入 IV 域
    # 并在 stage 末尾留了 IG 组，但 init 的 CORE 没跟上——plan 给出的
    # igsdio/igddio/njgs 典型值被 `p in CORE` 过滤掉，IG 页只能靠其它参数
    # 间接变化（实测 IG 误差 2.92，直接把 IV 聚合从 ~0.4 抬到 1.18）。
    _ig_core = any(str(k).lower().startswith(("ig@", "ig_"))
                   or "ig_vg" in str(k).lower()
                   for k in (state.get("data_curves") or {}))
    if _ig_core:
        _igp = [p for p in ig_param_group() if p not in CORE]
        CORE.extend(_igp)
        print(f"         IG 页存在 → 初值候选纳入 {_igp or '（知识库无新增）'}")

    # ① 候选的共同底：模型卡默认值。不继承工程里残留的上轮拟合结果 ——
    #    那等于"带着答案跑"，fit 就失去了验证意义。
    base = {}
    for p in CORE:
        d = (kb.get(p) or {}).get("default")
        if isinstance(d, (int, float)):
            base[p] = float(d)

    # 激活初值：默认值落在数据可观测范围外的参数（如 vdsatcv 默认 100V > Vds 范围），
    # 用数据维度范围中点激活。这是搜索的【前提】——不激活，单参数步/组合步都调不动。
    act = activation_inits(state.get("dataset_profile") or {})
    for p, v in act.items():
        if p in CORE:
            base[p] = v
            print(f"         激活 {p} ← 数据维度范围中点 {v:g}")

    # ①b 初值覆盖：从上一轮最佳参数继续（仅 CORE 参数，需实测裁决）
    _ip = ctx.get("init_params") or {}
    if _ip:
        _used, _skipped = {}, []
        for p, v in _ip.items():
            if p in CORE and isinstance(v, (int, float)):
                base[p] = float(v)
                _used[p] = float(v)      # 不要 round：1e-9 会被舍成 0
            else:
                _skipped.append(p)
        if _used:
            print(f"         初值覆盖（上轮最佳）：{_used}")
        if _skipped:
            print(f"         初值中非 CORE 参数不覆盖：{_skipped}")

    # ② 覆盖项 B：plan 的典型值
    nom = {p: v for p, v in _SEARCH_NOMINAL.items() if p in CORE}

    # ③ 覆盖项 C：从曲线反推 —— 按【物理域】各自取特征，不限定 IV。
    curves = state.get("data_curves") or {}

    def _cap_endpoint(prefix: str, end: str = "low", vds_rank: str = "max"):
        """取电容曲线的「语义端点」，跨条件取中位数。

        ⛔ 2026-10-31 修正：以前统一取最大 x，把 cgso 取成了**导通高平台**。
        物理上 cgso 是关断时的源端交叠电容（Cgs 低 Vgs 端）；cgdo/cdso
        是高 Vds 下的底值（Cgd/Cds 曲线的低 Vgd/Vds 端）。
        参数：
          end      low=曲线左端（关断/高 Vds），high=右端（导通/低 Vds）
          vds_rank 优先使用哪个 Vds 页（max=最高 Vds，最接近纯交叠）
        取端部 20% 点的中位数，避开单点噪声。只给「量级候选」，由 init 实测裁决。
        """
        ks = [k for k in curves if str(k).split("@")[0] == prefix]
        if not ks:
            return None

        def _vds(k):
            m = re.search(r"vds=([\d.]+)", str(k))
            return float(m.group(1)) if m else None

        with_vds = [k for k in ks if _vds(k) is not None]
        if with_vds and vds_rank in ("max", "min"):
            target = (max if vds_rank == "max" else min)(_vds(k) for k in with_vds)
            ks = [k for k in with_vds if _vds(k) == target] or with_vds
        vals = []
        for k in ks:
            pts = sorted(curves[k], key=lambda p: p[0])
            if len(pts) < 3:
                continue
            n = max(1, len(pts) // 5)
            seg = pts[:n] if end == "low" else pts[-n:]
            ys = sorted(abs(y) for _, y in seg if y != 0)
            if ys:
                vals.append(ys[len(ys) // 2])
        return sorted(vals)[len(vals) // 2] if vals else None

    data_over = {}
    # cgso / cgdo / cdso 都对应「关断/高 Vds」端的交叠电容；取最高 Vds 页的低端。
    for _cap, _p in (("Cgs", "cgso"), ("Cgd", "cgdo"), ("Cds", "cdso")):
        _v = _cap_endpoint(_cap, end="low", vds_rank="max")
        if _v:
            data_over[_p] = round(_v, 20)
            print(f"         反推 {_p} ← {_cap} 低端(Vds=max) 值 {_v:.3e}")
    # cgdl 必须非 0：由 Cgd 的低/高 Vds 峰值差反推（否则 Cgd 无衰减、J 盲区）
    _v = _zero_scale("cgdl", curves)
    if _v:
        data_over["cgdl"] = round(_v, 20)
        print(f"         反推 cgdl ← 数据量级 {_v:.3e}（代码补充）")

    # Cgd 随 Vds 的衰减 → 联合反推 (vdsatcv, cgdo, cgdl)。
    # 比上面单点反推更自洽：三者是同一个公式里的参数，分开估会互相抵消
    # （实测 vdsatcv=50 > 最大 Vds=40 时全程不饱和，Cgd 比值压不下来）。
    _fit = _cv_vdsat_fit(curves)
    if _fit:
        data_over["vdsatcv"] = round(_fit["vdsatcv"], 4)
        data_over["cgdl"] = round(_fit["cgdl"], 20)
        data_over["cgdo"] = round(_fit["cgdo"], 20)
        print(f"         反推 vdsatcv/cgdo/cgdl ← Cgd-Vds 衰减联合拟合："
              f"vdsatcv={_fit['vdsatcv']:.2f}V cgdo={_fit['cgdo']:.3e} "
              f"cgdl={_fit['cgdl']:.3e}（{_fit['n']} 页，rms={_fit['rms']:.1e}，"
              f"比值 {_fit['ratio']:.2f}）")

    # 阈值：恒流法；数据里没有 Id-Vg 页时 voff_est 保持默认
    data_over["voff"] = round(voff_est, 3)

    # ── IV → 迁移率 u0 ───────────────────────────────────────────────
    # 速查表步骤 4：低 Vd + 低 Vg 的 Id-Vg 线性坐标拟合（首选）。
    # ⛔ 2026-11-01：Ron 公式 `1/(Ron·Cox·W/L·Vov)` 把 Vov 当 Vgs−voff，
    # 而 ASM-HEMT 的有效过驱动是表面势 (Vg0−psim)，实测偏小 15 倍
    # （0.00225 vs 正确 ~0.03，速查表参考 33e-3）。Ron 只作兜底。
    _dims = ((state.get("dataset_profile") or {}).get("dimensions") or {})
    _w_list, _l_list = _dims.get("w") or [], _dims.get("l") or []
    _nf_list = _dims.get("nf") or []
    # W 口径统一为「单指宽 × nf」。数据 device 的 w 是单指宽（200µm），
    # 模型 Id 对应总宽（×nf=6），反推 u0 必须用总宽，否则系统偏 6 倍。
    _w_um = float(_w_list[0]) if _w_list else 1200.0
    _nf = float(_nf_list[0]) if _nf_list else 1.0
    _w_tot_um = _w_um * max(_nf, 1.0)
    _l_um = float(_l_list[0]) if _l_list else 0.25
    _u0_fit = _u0_from_lowvd_idvg(curves, _w_tot_um, _l_um)
    if _u0_fit:
        data_over["u0"] = round(_u0_fit, 8)
    # ⛔ 单点 Id 自标定默认关闭（2026-11-05 实测）：标定时其他参数仍是初值，
    # 模型 Id 的偏差会全部记到 u0 头上——内部实验 里模型 Id 0.243 已高于数据 0.208，
    # 插值反而把 u0 从 0.0058 调到 0.0048（更小）。改用下面的「组合候选 + 全域误差裁决」。
    # 函数保留，需要时可开 prepare.u0_calibrate=true 做对照。
    if data_over.get("u0") and cfg("prepare", "u0_calibrate", default=False):
        _u0_cal = await _calibrate_u0_by_sim(mcp, ctx, curves, float(data_over["u0"]))
        if _u0_cal:
            data_over["u0"] = round(_u0_cal, 8)
    if not _u0_fit:
        _ron = _linear_region_ron(curves)
        if _ron:
            _res, _vgs_max = _ron
            _eps = float((kb.get("epsilon") or {}).get("default") or 0.0)
            _tbar = float((kb.get("tbar") or {}).get("default") or 0.0)
            if _eps > 0 and _tbar > 0 and _l_um > 0:
                _cox = _eps / _tbar
                _wl = _w_tot_um / _l_um
                _vov = _vgs_max - voff_est
                if _res > 0 and _wl > 0 and _vov > 0:
                    _u0 = 1.0 / (_res * _cox * _wl * _vov)
                    data_over["u0"] = round(_u0, 8)
                    print(f"         反推 u0（Ron 兜底，可能偏小）← Ron={_res:.3g}Ω "
                          f"Cox={_cox:.3g} W_tot/L={_wl:.0f} Vov={_vov:.2f}V "
                          f"→ u0={_u0:.4g}")
            else:
                print("         ⚠️ 缺 epsilon/tbar/尺寸，u0 无法反推")
        else:
            print("         ⚠️ 无 Id-Vg 低 Vd 切片且无 Id-Vd 线性区，u0 不反推")

    # ── IV → 亚阈因子 nfactor：从亚阈摆幅 SS 反推 ──────────────────────
    #   SS = 59.5 mV/dec × (1 + NFACTOR + CDSCD·Vds)  ⟹  NFACTOR ≈ SS/59.5 − 1
    # 但对采样密度有硬要求：亚阈区必须真的被采到。
    #   · 够（≥4 点 / ≥0.3V 跨度 / ≥2 decade / R²>0.98）→ 直接给精确初值
    #   · 不够 → 只把【搜索范围】收窄到量级区间，挡住 LLM 给出 0.1 或 1.6 这类离谱值，
    #             但不假装能给出精确值（实测 0.5V 步长时亚阈段只有 1 个真实点）
    # ── IV → DIBL 系数 eta0：从两条 Vds 的亚阈阈值偏移反推 ────────────
    #   eta0 ≈ ΔVth / ΔVds。默认 1e-9 与数据要求的量级差 6~7 个数量级，
    #   相对步长爬不到，必须直接激活。
    _dibl = _dibl_eta0(curves)
    if _dibl and _dibl.get("eta0"):
        data_over["eta0"] = round(_dibl["eta0"], 8)
        _vs = _dibl.get("vdscale")
        if _dibl.get("n_vds", 0) >= 4 and _vs:
            data_over["vdscale"] = float(_vs)
        print(f"         反推 eta0 ← DIBL 拟合: eta0={_dibl['eta0']:.4g}, "
              f"vdscale={_vs:g}, iref={_dibl.get('iref', 0):.3g}A"
              f"（{_dibl['n_vds']} 个 Vds, resid={_dibl.get('resid', 0):.1e}）")
        # ── voff 与 eta0 强耦合，必须同步修正 ──────────────────────
        #   Voff_dibl = voff − eta0·f(Vds)   ⟹   voff ≈ V_th + eta0·f(Vds_ref)
        # eta0≈1e-9 时这一项可忽略（所以过去「恒流阈值直当 voff」碰巧成立）；
        # eta0=0.4 时该项有 1.8V —— 不修正会让模型阈值偏负 2.7V（实测 vth=-5.48）。
        _S_v = float(_vs or 5.0)
        _vdss = []
        for _k2 in (state.get("data_curves") or {}):
            if str(_k2).startswith("Id@vds="):
                try:
                    _vdss.append(float(str(_k2).split("=")[1]))
                except ValueError:
                    pass
        if _vdss:
            _v_ref = min(_vdss)
            _f_ref = _dibl_shape(_v_ref, _S_v)
            _voff_adj = voff_est + _dibl["eta0"] * _f_ref
            data_over["voff"] = round(_voff_adj, 4)
            print(f"         voff 扣 DIBL 修正：{voff_est:.3f} + eta0·f({_v_ref:g},{_S_v:g}) "
                  f"= {_dibl['eta0']*_f_ref:+.3f} → {_voff_adj:.3f}")
    elif _dibl:
        print(f"         亚阈 DIBL 不可测（{_dibl.get('reason')}）→ eta0 不反推")
    elif curves:
        print("         亚阈 DIBL：Id-Vg 页不足 2 个 Vds → eta0 不反推")

    _ss = _subthreshold_swing(curves)
    if _ss is None:
        print("         亚阈反推：无 Id-Vg 页 → nfactor 保持默认/plan 值")
    elif not _ss.get("ss_mv_dec"):
        print(f"         ⚠️ 亚阈采样不足（{_ss.get('reason')}）→ nfactor 不反推；"
              f"该参数的可靠性受数据密度限制")
    else:
        _nf = max(0.0, _ss["ss_mv_dec"] / 59.5 - 1.0)     # 忽略 CDSCD·Vds 项
        if _ss.get("reliable"):
            data_over["nfactor"] = round(_nf, 4)
            print(f"         反推 nfactor ← SS={_ss['ss_mv_dec']:.0f}mV/dec "
                  f"（{_ss['n_seg']} 段 @ Vgs {_ss['vgs_from']:g}~{_ss['vgs_to']:g}，"
                  f"{_ss['decades']:.1f} decade，cv={_ss['cv']:.1%}）→ {_nf:.3f}")
        else:
            # 斜率不够一致但仍给量级：只收窄搜索范围，挡住 LLM 的离谱值
            _lo, _hi = max(0.0, _nf * 0.6), max(0.4, _nf * 1.8)
            _SEARCH_BOUNDS["nfactor"] = (_lo, _hi)
            print(f"         ⚠️ 亚阈段不够稳定（cv={_ss.get('cv', 0):.1%}, "
                  f"span={_ss.get('span_v', 0):.3f}V, "
                  f"decades={_ss.get('decades', 0):.2f}, "
                  f"段数={_ss.get('n_seg', 0)}）"
                  f"→ nfactor 只做量级约束 [{_lo:.2f}, {_hi:.2f}]（粗估 {_nf:.2f}）")

    # 仍为 0 的参数没有相对尺度，reach≈0 永远调不动。
    # 用【plan 依数据给出的范围】取中点只是「让它能动」，不是「它大概是多少」——
    # 所以单独成候选，交给实测裁决，不混进基线。
    for p in CORE:
        if (base.get(p) or 0) == 0 and (data_over.get(p) or 0) == 0 \
                and p in _SEARCH_BOUNDS:
            b = _SEARCH_BOUNDS[p]
            if b[1] > b[0]:
                if b[0] > 0:
                    data_over[p] = (b[0] + b[1]) / 2
                else:
                    # 下界为 0（如 ua[0,0.1]）时，旧代码直接跳过 → 参数永远为 0、
                    # 相对步长无意义、fit 调不动（内部实验 实测 ua=0，IV 少一个自由度）。
                    # 回退顺序：数据反推量级 > 跨度的 5%（只用于「让它能动」，仍交给候选裁决）。
                    _zs = _zero_scale(p)
                    data_over[p] = (_zs if isinstance(_zs, (int, float)) and _zs > 0
                                    else (b[1] - b[0]) * 0.05)

    # ④ 候选评估：默认 / 默认+典型值 / 默认+数据反推。取实测误差最小者。
    #    若传了 init_params，base 已是「上轮最佳」，第一个候选就代表它。
    _base_name = "上轮最佳初值" if _ip else "模型卡默认"
    cands = [(_base_name, {})]
    if nom:
        cands.append(("默认 + plan 典型值", nom))
    if data_over:
        cands.append(("默认 + 数据反推", data_over))
        # 知识库参考值候选——知识库 u0 提法是「ref_value 起步 + 线性区 gm
        # fit」（all.json extraction: 33.29e-3），而不是只靠解析反推。
        _kb_u0 = _kb_ref_numeric("u0")
        if _kb_u0 and _kb_u0 > 0:
            _ov_ref = dict(nom or data_over)
            _ov_ref["u0"] = _clip_domain(_kb_u0, "u0")
            cands.append(("知识库参考值 u0", _ov_ref))
        # u0/rsc/rdc 量级候选（2026-11-05）：u0 解析反推系统性偏小，而它被压小的
        # 主要补偿对象是 access 电阻（rsc/rdc 初值 1e-4，真值 1.5e-3/3e-3，差 15–30 倍，
        # init 目前不反推这两个）。单点 Id 标定会被其他参数的初值误差污染
        # （内部实验 实测反而把 u0 调到更小），改为「组合候选 + 全域误差裁决」。
        _u0b = float(data_over["u0"])
        # 电阻基准取模型卡当前值（data_over 里没有 rsc/rdc——init 不反推它们）
        _rbase = {r: float(base.get(r) or 0.0) for r in ("rsc", "rdc")}
        for _mu, _name in ((3.0, "u0×3"), (10.0, "u0×10")):
            _ov = dict(data_over)
            _ov["u0"] = _clip_domain(_u0b * _mu, "u0")
            if _ov["u0"] == _u0b:
                continue
            cands.append((f"反推·{_name}", _ov))
            if all(v > 0 for v in _rbase.values()):
                _ov2 = dict(_ov)
                for _r, _v in _rbase.items():
                    _ov2[_r] = _clip_domain(_v * 10.0, _r)
                cands.append((f"反推·{_name}+rsc/rdc×10", _ov2))
    # LLM 的 reinit：作为最高优先级候选，仍走实测裁决（不强制采用）
    _reinit = {p: float(v) for p, v in (state.get("reinit_params") or {}).items()
               if isinstance(v, (int, float)) and p in CORE}
    if _reinit:
        cands.insert(0, ("LLM reinit 初值", _reinit))
        print(f"         reinit 候选（LLM 指定）：{_reinit}")

    base_err = (state.get("baseline") or {}).get("agg")
    # 初值阶段护栏改回「软惩罚」，
    # 但 voff 例外——必须在恒流法多页中位数 ±2σ 内。
    _pen = float(cfg("prepare", "init_guard_penalty", default=0.05))
    _voff_lo = _voff_hi = None
    if _vmm:
        _voff_lo = float(_vmm["median"]) - 2.0 * float(_vmm["sigma"])
        _voff_hi = float(_vmm["median"]) + 2.0 * float(_vmm["sigma"])
        print(f"         初值 voff 硬约束：恒流法中位数 {_vmm['median']:.3f} V"
              f" ±2σ({_vmm['sigma']:.3f}) → [{_voff_lo:.3f}, {_voff_hi:.3f}]")
    best = None
    _voff_fb = None   # 全部越界时：距离最近的候选
    for _ci, (name, over) in enumerate(cands):
        cur = dict(base); cur.update(over)
        for p, v in cur.items():
            await mcp.setp(ctx, p, v)
        # 候选「模型卡默认」就是 health 算基线时的那组参数，直接复用，省一次仿真。
        # 但传了 init_params 时 base 已被改写，那个基线误差不再对应当前参数，必须重测。
        agg1 = base_err if (not over and not _ip) else None
        if agg1 is None:
            # r87：与 health 同口径——Id 线性、IG 对数；避免 IG 跨数量级主导裁决
            agg1, _ = await _eval_with_ig_log(
                mcp, ctx, state.get("dataset_profile"), _eval_doms,
                f"initcand{_ci}")
        # 护栏只做软惩罚（每违反一项 +5% 误差，系数可配），不再直接淘汰。
        _gbad = await _init_guard_violations(
            mcp, ctx, state.get("plan") or {}, f"initg{_ci}", _eval_doms)
        _voff_c = float(cur.get("voff", base.get("voff") or 0.0))
        _voff_ok = (_voff_lo is None or _voff_lo <= _voff_c <= _voff_hi)
        print(f"         候选「{name}」→ 误差 "
              f"{'评估失败' if agg1 is None else f'{agg1:.4f}'}"
              f"｜护栏违反 {('、'.join(_gbad)) if _gbad else '无'}"
              f"｜voff={_voff_c:.3f}{'' if _voff_ok else ' ⛔越界'}")
        if agg1 is None:
            continue
        _key = agg1 * (1.0 + _pen * len(_gbad))
        if not _voff_ok:
            if _voff_lo is not None:
                _dist = min(abs(_voff_c - _voff_lo), abs(_voff_c - _voff_hi))
                if _voff_fb is None or _dist < _voff_fb[0]:
                    _voff_fb = (_dist, _key, name, cur)
            continue
        if best is None or _key < best[0]:
            best = (_key, name, cur)

    if best is None and _voff_fb is not None:
        # 没有候选满足 voff 硬约束：取最接近者，并把 voff 夹到 ±2σ 边界
        _, _k, _n, _cur = _voff_fb
        print("         ⚠️ 无候选的 voff 在恒流法 ±2σ 内 → 取最接近者并夹到边界")
        _cur2 = dict(_cur)
        _cur2["voff"] = min(max(float(_cur2.get("voff", _vmm["median"])),
                                _voff_lo), _voff_hi)
        best = (_k, _n + "（voff 夹边界）", _cur2)
    if best is None:      # 全部评估失败：退回默认，交给 fit 去暴露问题
        best = (base_err if base_err is not None else 1e9,
                "模型卡默认（评估失败兜底）", dict(base))
    _bkey, name, init = best
    agg1 = _bkey if isinstance(_bkey, (int, float)) else base_err
    for p, v in init.items():
        await mcp.setp(ctx, p, v)
    print(f"         采用初值「{name}」={init}")
    # r41：反推值可能超出 LLM 给的搜索范围 → 扩展范围，避免坐标步被夹到边界
    _extend_search_bounds(init)
    if agg1 is not None and base_err is not None:
        d = (agg1 - base_err) / max(abs(base_err), 1e-9)
        print(f"         初值检验：基线 {base_err:.4f} → {agg1:.4f}"
              f"（{'+' if d > 0 else ''}{d*100:.1f}%）")

    # ④b vdsatcv 一维实测扫描（2026-11-01）
    # 公式反推（_cv_vdsat_fit）用端点近似，在完整模型里会偏得很远
    # （实测反推 26.7 V → Cgd 比值 1.45，目标 4.22；而实测 48 V 才对）。
    # 所以这里用真实仿真在数据 Vds 上限附近扫一遍，按 plan 的 loss
    # （含 Cgd 比值特征）选起点。只扫 CV 有 Cgd 页时。
    _cvd = []
    for _k in curves:
        if str(_k).startswith("Cgd@"):
            try:
                _cvd.append(float(str(_k).split("=")[1]))
            except (IndexError, ValueError):
                pass
    if len(_cvd) >= 3 and "vdsatcv" in init and _main_dom != "cv":
        print("         [vdsatcv] 初模域非 cv → 跳过该扫描（留到 CV 阶段）")
    if len(_cvd) >= 3 and "vdsatcv" in init and _main_dom == "cv":
        _vmax = max(_cvd)
        _plan0 = dict(state.get("plan") or {})
        _prof0 = state.get("dataset_profile")
        _grid = sorted({round(_vmax * f, 4)
                        for f in (0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5)}
                       | {float(init["vdsatcv"])})
        _scan = []
        _base_sc = None
        for _s in _grid:
            _q = dict(init)
            _q["vdsatcv"] = _s
            try:
                _sc, _e, _ = await evaluate_point(
                    mcp, ctx, _q, f"initvdsat_{_s:g}", _prof0, _plan0,
                    domains={"cv"})
            except Exception as _ex:
                print(f"         [vdsatcv] {_s:6.2f} V 评估失败：{_ex}")
                continue
            _scan.append((_sc, _e, _s))
            if _s == float(init["vdsatcv"]):
                _base_sc = _sc
            print(f"         [vdsatcv] {_s:6.2f} V → loss="
                  f"{'失败' if _sc is None else f'{_sc:.4f}'} err={_e}")
        _ok = [x for x in _scan if x[0] is not None]
        if _ok:
            _sc0, _e0, _s0 = min(_ok)
            if _base_sc is None or _sc0 < _base_sc:
                init["vdsatcv"] = _s0
                print(f"         vdsatcv 实测扫描：采用 {_s0:.2f} V"
                      f"（loss {_base_sc} → {_sc0:.4f}）")
            else:
                print(f"         vdsatcv 实测扫描：保留 {init.get('vdsatcv'):g} V"
                      f"（loss {_base_sc:.4f} ≤ 扫描最优 {_sc0:.4f}）")
        for _p, _v in init.items():
            await mcp.setp(ctx, _p, _v)
        # loss 含特征项，不能直接当 err；重测一次聚合误差作为回滚兜底
        agg1, _ = await mcp.view_pages(ctx, _prof0, domains={_main_dom})
        print(f"         初值最终误差：{agg1 if agg1 is None else f'{agg1:.4f}'}")

    # 阈值特征 + 硬护栏：plan 可能整套漏掉「阈值位置」（实测只定义了斜率/膝点/
    # NDC），于是 voff 成了唯一无约束又能改变整条曲线的参数，被拿去补偿别的量。
    # 这里由代码补一条 vth_lin 特征 + ±2σ 容差的 hard 护栏。
    plan = dict(state.get("plan") or {})
    _vds_ref = None
    for _k in (state.get("data_curves") or {}):
        if str(_k).startswith("Id@vds="):
            try:
                _v = float(str(_k).split("=")[1])
            except ValueError:
                continue
            if _vds_ref is None or _v < _vds_ref:
                _vds_ref = _v                       # 最低 Vds：DIBL 影响最小
    if _vds_ref is not None:
        _sigma = float((_vmm or {}).get("sigma") or 0.0)
        plan = _ensure_vth_feature(plan, voff_est, _sigma, _vds_ref, _w_um0)
        print(f"         阈值护栏：vth_lin @Vds={_vds_ref:g}，基准 {voff_est:.3f} V"
              f"（容差 {'±2σ' if _sigma > 0 else '默认 10%'}）")

    # 初值就是合法的回滚兜底：不写进去，第一次 fit 无论好坏都会覆盖 best_err，
    # rollback 便回不到干净起点（2026-11-01 修）。
    return {"params": init, "stage": 0, "loop_count": 0, "fingerprints": [],
            "plan": plan, "history": ["init"],
            "best_err": agg1 if agg1 is not None else 1e9,
            "best_params": dict(init),
            # 每域最优表从此处开始累积（初模不回滚到全局 best）
            "best_by_domain": {}, "best_global_err": None,
            "cross_domain_switched": False}


async def llm_pick_subset(state, candidates, J, cur_values,
                          stage_name: str, stage_params: list) -> list:
    """J 出候选，LLM 基于物理先验选本轮真正要调的参数。

    LLM 选不出、或选了候选之外的 → 回退到数值默认（候选全选）。
    """
    if len(candidates) <= 1:
        return candidates
    kb = kb_params()
    cands = []
    for p in candidates:
        meta = kb.get(p) or {}
        jv = J.get(p) if isinstance(J, dict) else None
        cands.append({
            "param": p,
            # J 可能是 None（向量导出失败 / 参数值为 0），不能直接喂给 _norm
            "norm": round(_norm(jv), 4) if jv else 0.0,
            "reach": round(param_reach(p, cur_values.get(p)), 3),
            "group": meta.get("group"),
            "desc": meta.get("desc"),
        })
    # 特征偏离（前 3）：选参时优先照顾偏离最大的目标特征
    _fv = state.get("feature_values") or {}
    _fb = state.get("feature_baseline") or {}
    _devs = []
    for k, v in _fv.items():
        b = _fb.get(k)
        if isinstance(v, (int, float)) and isinstance(b, (int, float)) and abs(b) > 1e-12:
            _devs.append((abs(v - b) / abs(b), k, v, b))
    _devs.sort(reverse=True)
    feature_dev = (json.dumps(
        [{"feature": k, "dev": round(d, 3),
          "model": f"{v:.4g}", "data": f"{b:.4g}"}
         for d, k, v, b in _devs[:3]], ensure_ascii=False)
        if _devs else "（无）")
    try:
        g = eval_guardrails(
            state.get("plan") or {},
            model_curves=state.get("model_curves"),
            data_curves=state.get("data_curves"))
        # r21：护栏摘要必须带语义——只给 name/status 时，选参 LLM 看不到
        # “这条护栏想保护什么、当前离基线多远”（内部实验：cgd_ratio 的 why 是
        # 下限保护，但 rule 被写成上限；选参时没有任何上下文能发现矛盾）。
        g_brief = [{"name": x.get("name"), "status": x.get("status"),
                    "rule": x.get("rule"),
                    "current": x.get("current"),
                    "baseline": x.get("baseline"),
                    "why": x.get("why")}
                   for x in g if x.get("status") != "pass"]
        resp = await _ask(
            PICK_PROMPT.format_messages(
                stage_name=stage_name,
                stage_params="、".join(stage_params),
                best_err=state.get("best_err"),
                feature_dev=feature_dev,
                guardrails=json.dumps(g_brief, ensure_ascii=False),
                last_action=json.dumps(state.get("last_action") or {},
                                       ensure_ascii=False)[:500],
                candidates=json.dumps(cands, ensure_ascii=False),
            ),
            thinking=False, tag="pick")
        d = extract_json(_text_of(resp.content))
        picked = [p for p in (d.get("subset") or []) if p in candidates]
        if picked:
            print(f"         LLM 选参：{picked}（{str(d.get('reason', ''))[:60]}）")
            return picked
    except Exception as e:
        print(f"         (LLM 选参失败 {type(e).__name__}，用数值默认)")
    return candidates


async def fit_node(state: AgenticState, runtime: Runtime) -> dict:
    """Phase 3：按当前 stage 做有界模式搜索（set_param 驱动，不调 optimize）。"""
    ctx = runtime.context
    mcp: McpClient = ctx["mcp"]
    st = state.get("stage", 0)
    plan = state.get("plan") or {}
    # r167：亚阈段的 Vth 估计（数据恒流法阈值优先，回退当前 voff），
    # 供 evaluate_point 内的亚阈对数计算使用。
    ctx["subthreshold_vth"] = _vth_estimate(state)
    # r169：亚阈攻关模式按 stage 统一判定（不是按当前候选动了哪些参数）。
    _stages_fit = effective_stages(state)
    _st_ps = (set(_stages_fit[st][1] or [])
              if st < len(_stages_fit) and len(_stages_fit[st]) > 1 else set())
    ctx["subth_mode"] = bool(_st_ps & _subth_params(plan))
    # r178：亚阈模式的硬约束基准（当前线性 err / 当前 voff）
    # r183：基线不再用回滚的旧 err，而是在第一次评估「当前参数点」时设定，
    # 避免旧 err 与实际模型误差不一致导致所有候选（含当前点）全 inf。
    ctx["_subth_base_err"] = None
    ctx["_subth_base_params"] = dict(state.get("params") or {})
    if ctx["subth_mode"] and not _quiet_mode():
        print(f"         [subth] stage {st} 进入亚阈攻关模式"
              f"（参数 {sorted(_st_ps & _subth_params(plan))}）")
    # r67：fit 是长节点；进入时先落一份安全断点（故障可回到本 stage 起点，
    # 不必从头 prepare/init/plan）。_state 同时供 resume_run.py 使用。
    try:
        _dump_live({**state, "_safe": True}, ctx)
        _j("safe", where="fit_start", stage=st)
    except Exception:
        pass
    # r53：固定模型参数不参与任何搜索/扫描/J
    _fixed_now = set((ctx.get("fixed_params") or {}))
    # r42：记录当前点已违反的硬护栏——本轮候选不因这些护栏被拒
    try:
        _bg = eval_guardrails(plan, model_curves=state.get("model_curves") or {},
                              data_curves=ctx.get("data_curves") or {})
        _bv = {x.get("name") for x in _bg
               if x.get("severity") == "hard" and x.get("status") == "violated"}
        set_base_violations(_bv)
        if _bv:
            print(f"         [guard] 当前点已违反 {sorted(_bv)} → 本轮不据此拒绝候选")
    except Exception:
        set_base_violations(set())

    # ── 耦合组体检 + 跨组合并（整个运行只做一次）──
    scan = state.get("coupling_scan") or {}
    _scan_err = state.get("scan_at_err")
    _scanned_doms = list(state.get("scan_domains") or [])
    # r47：耦合组体检按域进行——只在**当前 stage 所属域**首次 fit 时扫本域的组。
    # 初模阶段（A/B）不提前扫其他域：未初模的域（如 CV 电容全 0、S 偏差 10 倍）
    # 扫出的方向/尺度没有意义，还会污染组合并。跨域共享组留给 C/D 阶段。
    _stages0 = effective_stages(state)
    _st0 = int(state.get("stage", 0))
    _cur_dom0 = None
    if _st0 < len(_stages0):
        _g0 = _stages0[_st0]
        _cur_dom0 = _domain_of_stage(_g0[0], _g0[1] if len(_g0) > 1 else None)
    _scan_now = {}
    if _cur_dom0 and _cur_dom0 not in _scanned_doms:
        # r163：scan 之前先校验切域条件。跨域回访/断点恢复时本域往往已经
        # 拟合好（域误差 ≤ domain_exit_pct 且最差页 ≤ page_gate_threshold），
        # 此时不必再扫耦合组（每组约 1-2 分钟），直接跳到下一域。
        # 判据必须包含页级门：`_domain_gate` 在「全部 stage 访问完」时
        # 会直接切下一域，末尾的页级门不参与该分支（实测 worst=0.20
        # 仍切域）。`_domain_complete` 同时检查域误差与最差页。
        # 本域页必须存在：跨域回访时 per_page 可能只含上一域的页，
        # 此时 worst 取默认 0 会把「未测」误判成达标，直接切走。
        _per_dom0 = {p: v for p, v in (state.get("per_page") or {}).items()
                     if _domain_of_page(p) == _cur_dom0}
        if _per_dom0 and _domain_complete(state, _stages0, _cur_dom0):
            _gate_pre = _domain_gate(state, _stages0)
            if _gate_pre and _gate_pre.get("stage") is not None:
                print(f"         [scan] 域 {_cur_dom0} 已达标 → 跳过体检："
                      f"{_gate_pre['why']}")
                return {"stage": int(_gate_pre["stage"]),
                        "coupling_scan": scan, "scan_domains": _scanned_doms,
                        "plan": plan, "status": "running"}
        print(f"         [scan] 域 {_cur_dom0} 的耦合组体检（只扫本域组）...")
        # 恢复兜底（2026-11-05 r7）：scan 内部的“每组恢复”没有 try/finally，
        # 任一组评估抛异常就会把试探参数留在模型里（内部实验 实测：
        # cgso/cgdo/cgdl 被留坏，CV 误差从 0.49 涨到 4.4）。
        # 这里在调用前后做全量快照/恢复，保证无论 scan 内部如何退出都不污染参数。
        _scan_snap = {}
        for _k, _v in (state.get("params") or {}).items():
            if _v is None:
                continue
            try:
                _cur = await mcp.getp(ctx, _k)
            except Exception:
                _cur = None
            _scan_snap[_k] = float(_cur) if _cur is not None else float(_v)
        try:
            _scan_now = await scan_coupling_groups(
                mcp, ctx, state, domains={_cur_dom0})
            if _fixed_now and _scan_now:
                _kept_scan = {}
                for _gk, _gv in _scan_now.items():
                    _ps = {x for x in re.split(r"[+,/\s]+", str(_gk)) if x}
                    if _ps & _fixed_now:
                        print(f"         [fixed] 跳过含固定参数的耦合组 {_gk}")
                        continue
                    _kept_scan[_gk] = _gv
                _scan_now = _kept_scan
            scan = {**scan, **_scan_now}
            _scanned_doms.append(_cur_dom0)
        finally:
            _restored = 0
            for _k, _v in _scan_snap.items():
                try:
                    await mcp.setp(ctx, _k, _v)
                    _restored += 1
                except Exception:
                    pass
            print(f"         [scan] 参数已全量恢复（{_restored} 个）")
        # 记录扫描时的误差水平：decide 据此区分「真没空间」与「基准差、步长不够」
        _scan_err = state.get("err")
    elif scan:
        print(f"         [scan] 域 {_cur_dom0 or '?'} 已体检过，跳过"
              f"（已扫域：{_scanned_doms}）")
    if _scan_err is not None:
        scan = {**scan, "_at_err": _scan_err}
    # 只把本轮（本域）的扫描结果并入阶段表；历史域的结果不重复合并
    if _scan_now and plan.get("stage_order"):
        # merge 前保存旧表，visited 按「参数覆盖」迁移到新表。
        # 的「当前 stage 及之前全部标已访问」会把合并组直接跳过：
        # 例如 u0+rsc+rdc 合并成 u0+ua+rsc+rdc+ns0accs+ns0accd 后，
        # 新增的 ua/ns0acc 从未被搜索（日志无该组 fit，ua 停在默认 2.5e-9）。
        _old_tab = effective_stages(state)
        plan = _merge_effective_groups(plan, _scan_now)
        state = {**state, "plan": plan, "groups_merged": True}
        _new_tab = effective_stages(state)
        _old_vis = {int(x) for x in (state.get("visited_stages") or [])
                    if 0 <= int(x) < len(_old_tab)}
        _covered = set()
        for _i in _old_vis:
            _covered |= set(_old_tab[_i][1])
        # 新组只有参数全被旧访问组覆盖才算已访问；合并组新增的参数
        # （ua/ns0acc）不在覆盖集里 → 保持未访问，域锁会要求真正搜一次。
        _vi = sorted({i for i, (_n, _ps) in enumerate(_new_tab)
                      if set(_ps) <= _covered})
        if not _vi:
            # 兜底：旧 visited 为空/全被合并吞掉时，仍按当前 stage 对齐，
            # 避免域完成判据永远缺项。
            _vi = sorted(set(range(min(st, len(_new_tab) - 1) + 1)))
        # 当前 stage 重定位：原当前组参数集合在新表中由哪个组承载
        if st < len(_old_tab):
            _cur_ps = set(_old_tab[st][1])
            _hosts = [i for i, (_n, _ps) in enumerate(_new_tab)
                      if _cur_ps <= set(_ps)]
            st = _hosts[0] if _hosts else min(st, len(_new_tab) - 1)
        state = {**state, "visited_stages": _vi}
        print(f"         [merge] 阶段表合并 → visited 按参数覆盖对齐 {_vi}"
              f"（当前 stage → {st}）")
    state = {**state, "coupling_scan": scan, "scan_domains": _scanned_doms}
    # scan 很贵（5–8 分钟/域），完成后立即落一次完整 state。
    # 否则恢复时 scan_domains 仍为空 → 每次恢复都重扫（实测已浪费 3 次）。
    try:
        _dump_live({**state, "_safe": True}, ctx)
    except Exception:
        pass

    stages = effective_stages(state)
    is_refine = False
    if st >= len(stages):
        if state.get("refine_done"):
            return {"status": "converged", "coupling_scan": scan, "plan": plan}
        # 区域阶段全部完成后：全局微调（refine）
        params = _refine_params(state)
        if not params:
            print("         [refine] 没有可微调参数 → 结束")
            return {"status": "converged", "refine_done": True,
                    "coupling_scan": scan, "plan": plan}
        is_refine = True
        name = "refine"
        st = len(stages)
    else:
        name, params = stages[st]
        if _fixed_now:
            _removed = [p for p in params if p in _fixed_now]
            params = [p for p in params if p not in _fixed_now]
            if _removed:
                print(f"         [fixed] 阶段 {name} 剔除固定参数：{_removed}")
            if not params:
                print(f"         [fixed] 阶段 {name} 参数全部固定 → 跳过搜索")
                return {"status": "skipped_fixed"}

    # 开关试验的配套参数探索（最多 5 轮，见 decide 的 switch_trial）
    _trial = state.get("switch_trial") or {}
    _explore = [p for p in (_trial.get("explore") or []) if bounds_for(p)]
    _is_explore = bool(_explore) and int(_trial.get("rounds", 0)) < _EXPLORE_MAX
    if _is_explore:
        params = list(dict.fromkeys(list(params) + _explore))
        print(f"         [switch] 配套参数探索"
              f"（第 {int(_trial.get('rounds', 0)) + 1}/{_EXPLORE_MAX} 轮）：{_explore}")
    if (state.get("plan") or {}).get("stage_order"):
        print(f"         （参数组来自 LLM 规划：{params}）")
    print(f"[fit   ] Phase 3 · stage {st}（{name}）")

    # 目标函数完全来自 plan.objective；没有 terms 就是纯误差搜索。
    obj = (state.get("plan") or {}).get("objective") or {}
    terms = [t for t in (obj.get("terms") or []) if isinstance(t, dict)]
    if terms:
        desc = "、".join(
            f"{t.get('feature')}→{t.get('target')}(w={t.get('weight', 1.0)})"
            for t in terms)
        print(f"         目标函数（plan）：err_w={obj.get('err_weight', 1.0)} ｜ {desc}")
    else:
        print("         目标函数：纯误差（plan 未指定 objective.terms）")

    if ctx.get("dry"):
        print("         --dry 跳过")
        return {"status": "dry"}

    # ── J 驱动的组内降维 ──────────────────────────────
    # 缓存 key 绑定【开关指纹】：J 是在当前开关下扰动得到的，开关一变（decide 的
    # switch_change → health/check 重新应用）整张 J 就失效了。只按 stage 名缓存会
    # 让 fit 用上旧开关下的灵敏度矩阵，选参与方向全错。
    sw_fp = switches_fingerprint(state.get("switches"))
    jac_cache = dict(state.get("jacobian_cache", {}))
    _jac_dom = _obs_domains(name, params)
    _jk = _jac_cache_key(ctx, state, name, params, _jac_dom)
    cached = jac_cache.get(name)
    if cached and (cached.get("switches_fp") != sw_fp
                   or cached.get("key") != _jk):
        print(f"         [J] 开关已变化（{cached.get('switches_fp')} → {sw_fp}）"
              f"→ 旧 J 失效，重新计算")
        cached = None
    if cached is None:
        # J 的观测源跟随阶段域（单域或跨域联合）。
        # J 只测本域参数：explore/耦合组可能带进跨域参数（如 CV 阶段的
        # ns0accs/ns0accd），它们在 CV 曲线上无响应，差分必为零、白耗仿真。
        _jac_skip = [p for p in params
                     if (_dom_of_param(p) or next(iter(_jac_dom))) not in _jac_dom]
        _jac_params = [p for p in params if p not in _jac_skip]
        if _jac_skip:
            print(f"         [J] 跳过跨域参数（本阶段域={sorted(_jac_dom)}）："
                  f"{_jac_skip}")
        print(f"         计算组内 J（{len(_jac_params)} 参数，约 1-2 分钟，"
              f"观测域={sorted(_jac_dom)}）...")
        # r38：把数据画像交给 export_vec，扰动后先重建视图再导出（否则 J 恒零）
        ctx["_jac_profile"] = state.get("dataset_profile")
        J, cur_values, jac_meta = await compute_group_jacobian(
            mcp, ctx, list(_jac_params), domains=_jac_dom)
        for p in _jac_skip:
            J[p] = None
            if p not in cur_values:
                cur_values[p] = await mcp.getp(ctx, p)
        norms = {p: round(_norm(J[p]), 6) for p in J if J[p]}
        jac_cache[name] = {"J": J, "cur": cur_values, "stage": st,
                           "norms": norms, "meta": jac_meta,
                           "switches_fp": sw_fp, "key": _jk}
        print(f"         J 列范数：{norms}")
        cached = jac_cache[name]
    J, cur_values = cached["J"], cached["cur"]
    # 缓存命中时也要取到 meta（首次计算时一并存入）
    jac_meta = cached.get("meta") or {}

    # 残差投影：用当前模型向量与数据向量算 Jᵀr
    # J 只用来「选参数」和「量灵敏度」，不用来「定方向」。
    # 原因：J 是 ±5% 中心差分的局部线性化，在亚阈指数区 / 高场塌陷区会给出反方向
    # （实测 voff 投影说该减小，实际增大才降误差）。模式搜索两个方向都试，
    # 方向预测只影响先后顺序，收益不足以抵消误导风险。
    proj = {}
    try:
        data_path = ctx.get("data_path")
        model_vec, _ = await export_vec(
            mcp, ctx, f"jac_base_{int(time.time())}", domains=_jac_dom)
        # 数据侧按同一观测域、同一源顺序拼接（与模型向量逐段对齐）
        data_vec = _data_vec_for_domains(ctx, _jac_dom, jac_meta) or []
        proj = compute_projection(J, model_vec, data_vec,
                                  expected_len=len(model_vec))
        top = sorted(proj.items(), key=lambda kv: -abs(kv[1]))[:4]
        # 仅记录残差方向，不参与搜索
        print(f"         Jᵀr 投影（仅参考，不用于定方向）："
              f"{ {p: round(v, 3) for p, v in top} }")
    except Exception as e:
        print(f"         ⚠️ 投影计算失败：{type(e).__name__}: {e}")

    # 特征偏离（参数 → 该参数映射特征的最大相对偏离），与 J 联合排序。
    # 只按 J 会把「J 大但特征已达标」排前、把「J≈0 但特征严重偏离」漏掉。
    _fv = state.get("feature_values") or {}
    _fb = state.get("feature_baseline") or {}
    _dev_map = {}
    for _it in ((state.get("plan") or {}).get("feature_to_param") or []):
        if not isinstance(_it, dict) or not _it.get("feature"):
            continue
        _f = _it["feature"]
        _v, _b = _fv.get(_f), _fb.get(_f)
        if not (isinstance(_v, (int, float)) and isinstance(_b, (int, float))
                and abs(float(_b)) > 1e-30):
            continue
        _d = abs(float(_v) - float(_b)) / abs(float(_b))
        for _p in (_it.get("params") or []):
            if _d > _dev_map.get(_p, 0.0):
                _dev_map[_p] = _d
    # reach 用双向最大值（不定方向，所以不按某一侧算）
    subset = select_independent(J, list(params), current=cur_values, proj=None,
                                feature_dev=_dev_map)
    print(f"         J 候选：{subset}（{len(params)} → {len(subset)}）")
    # 目标特征豁免：某个 objective.terms 指名的形状量严重偏离时，就算 J 局部测不出，
    # 也必须让对应参数进搜索 —— 否则 LLM 判断对了、执行层却调不动它。
    _pre_exempt = list(subset)
    subset = _apply_objective_exemption(state, state.get("plan") or {},
                                        list(params), subset, J)
    # r20：记录「豁免新增」的参数。它们必须强制保留到最终选参里——
    # 旧版豁免只改候选集，随后 llm_pick_subset 的整体赋值会把它覆盖掉
    # （内部实验：vdsatcv 被豁免进候选，LLM 选 [cgdl,cgdo,cgso] 后又被丢弃）。
    _exempt_added = [p for p in subset if p not in _pre_exempt]
    # J 只给候选；最终选哪些由 LLM 结合物理先验决定。
    # 2026-11-05 r10：候选集改为「stage 全部参数」——J 小不代表不重要，
    # vsat/u0/rsc/rdc 这类“全局大、局部 J 小”的参数必须让 LLM 能看到并选择
    # （内部实验 的 vsat 因 J=0.0078 被剔除，stage 3 只调了 lambda）。
    _cand_all = list(dict.fromkeys(list(subset) + [p for p in params if bounds_for(p)]))
    subset = await llm_pick_subset(state, _cand_all, J, cur_values, name, params)
    # r20：豁免参数强制保留（LLM 不能把「目标特征点名要修」的参数丢掉）。
    if _exempt_added:
        _merged = list(dict.fromkeys(list(subset) + _exempt_added))
        if _merged != list(subset):
            print(f"         [豁免] 强制保留：{_exempt_added}"
                  f"（LLM 选参 {list(subset)} → {_merged}）")
        subset = _merged

    # 域内评价（2026-11-05）：普通 stage 只按本域误差搜索——IV 初模不再为 CV
    # 让路，CV 初模反之；refine/机制探索仍用全域（本就该联合）。
    # r49：只有 D 阶段（refine）才用全域评价；机制探索仍在当前 stage 的域内，
    # 避免初模阶段（A/B）因 explore 触发 CV/S 仿真。
    _fit_dom = (None if is_refine
                else {_domain_of_stage(name, params)})
    if _fit_dom:
        print(f"         [fit] 域内评价：{sorted(_fit_dom)}")

    # ── 联合小网格（多域共享参数）────────────────────────────
    # 模式搜索是坐标下降：共享参数（voff 同时控 IV 的阈值和 CV 的台阶位置）
    # 会被推向单一数据域的局部最优（2026-11-03 实测：IV 最优 -2.70、CV 最优
    # -2.60）。先在本域 loss 下做 3^k 小网格，再交给坐标步细化。
    if (cfg("search", "joint_grid", default=True)
            and len(subset) >= 2 and not _is_explore and not is_refine):
        _stage_all = [p for p in params if bounds_for(p)]
        # 联合网格优先取 scan 判有效的组（按 delta 降序）：J 只是单参数灵敏度，
        # 组合方向由实测体检决定（例如 ua 的 J≈0，但 scan 的 u0+ua 有效）。
        _scan_pairs = []
        for _gk, _rec in (scan or {}).items():
            if not isinstance(_rec, dict) or not _rec.get("effective"):
                continue
            _ps = [p for p in (_rec.get("params") or []) if p in _stage_all]
            if len(_ps) >= 2:
                _scan_pairs.append((float(_rec.get("delta") or 0.0), _ps))
        _scan_pairs.sort(key=lambda x: -x[0])
        _jp = _scan_pairs[0][1] if _scan_pairs else []
        if len(_jp) < 2:
            _jp = [p for p in ((state.get("plan") or {}).get("joint_params") or [])
                   if p in subset]
        grid = await joint_grid_search(
            mcp, ctx, (_jp if len(_jp) >= 2 else subset), f"fit{st}",
            profile=state.get("dataset_profile"), plan=state.get("plan"),
            domains=_fit_dom)
        if grid:
            for _k, _v in grid["params"].items():
                cur_values[_k] = _v

    # 有界模式搜索：方向全部依赖实测（每参数 + / - 都试），目标与权重来自阶段目标
    res = await bounded_pattern_search(
        mcp, ctx, subset, f"fit{st}",
        max_rounds=(1 if (is_refine or _is_explore) else None),
        step_frac_override=(0.05 if (is_refine or _is_explore) else None),
        profile=state.get("dataset_profile"),
        plan=state.get("plan"),
        combos=load_combos(),
        coupling_scan=scan,
        stage_params=params,
        domains=_fit_dom)

    # ── 人读摘要：这一步动了哪个参数、误差怎么变 ──
    _chg = []
    for k in subset:
        b, a = cur_values.get(k), res["params"].get(k)
        if b is not None and a is not None and abs(a - b) > 1e-12 * max(abs(b), 1e-12):
            _chg.append(f"{k} {b:.4g}→{a:.4g}")
    _e0, _e1 = state.get("err"), res["err"]
    _dt = f"{( _e1 - _e0) / abs(_e0) * 100:+.1f}%" if _e0 and _e1 is not None else "—"
    print(f"[摘要] stage {st}（{name}）：改动 {', '.join(_chg) or '无'}｜"
          f"误差 {_e0 if _e0 is None else round(_e0,4)} → {_e1 if _e1 is None else round(_e1,4)}（{_dt}）")

    merged_params = {**state.get("params", {}), **res["params"]}
    # 同步校验：搜索过程只保证 setp 调用成功，不保证状态镜像一致。
    # 回读本组实际值写回 state，防止 state.params 与模型失配
    # （实测 iv_step12：state 认为 vsat=180k，模型实际 100k，机制快照据此回滚错点）。
    _drift = []
    for _k in subset:
        try:
            _v = await mcp.getp(ctx, _k)
        except Exception:
            _v = None
        if _v is not None:
            if abs(float(_v) - float(merged_params.get(_k, _v))) > 1e-12:
                _drift.append(f"{_k} {merged_params.get(_k):g}→{float(_v):g}")
            merged_params[_k] = float(_v)
    if _drift:
        print(f"         ⚠️ 状态回读修正：{', '.join(_drift)}")
    out = {"params": merged_params,
           "fit_loss": res["loss"], "fit_shape": res["shape"],
           "jacobian_cache": jac_cache, "selected_params": subset,
           "coupling_scan": scan, "scan_domains": _scanned_doms,
           "plan": plan, "groups_merged": True,
           "jac_proj": {k: round(v, 6) for k, v in proj.items()},
           "last_action": {"stage": st, "stage_name": name,
                           "params_before": {k: cur_values.get(k) for k in subset},
                           "params_after": {k: res["params"].get(k) for k in subset},
                           # 搜索过程摘要给 decide 看：哪些方向被接受、被拒几次、步长减半几次
                           "search": res.get("search")}}
    if _is_explore:
        out["switch_trial"] = {**_trial,
                               "rounds": int(_trial.get("rounds", 0)) + 1}
    # 记录历史最优：decide 回滚时用得上
    # 最优点的判据从「纯 err」改为「综合 loss」：
    # 只按 err 会漏掉「特征更准、某页误差略大」的点（iv_step12：id_peak 改善
    # 12% 但 ron 恶化，纯 err 变差）。旧 checkpoint 没有 best_loss 时回退到 err。
    # 本域 best 永远记录（按域内 loss 比较）；全局 best 只在
    # 交叉验证/联调/refine/S/PIV 更新，且用「全域估计误差」比较——
    # 不同域的 err/loss 尺度不同（IV 0.11 vs CV 0.64），直接比大小会把
    # 本域进展判成劣化（见 _best_scope_global 注释）。
    _dom_fit = next(iter(_fit_dom)) if _fit_dom else None
    _bd = dict(state.get("best_by_domain") or {})
    _pd = _bd.get(_dom_fit) if _dom_fit else None
    _better_d = False
    if res["err"] is not None:
        if _pd and _pd.get("loss") is not None and res.get("loss") is not None:
            _better_d = res["loss"] < _pd["loss"]
        else:
            _better_d = (_pd is None or _pd.get("err") is None
                         or res["err"] < _pd["err"])
    if _better_d:
        _bd[_dom_fit] = {
            "err": res["err"],
            "loss": res.get("loss"),
            "params": dict(merged_params),
            "switches": dict(state.get("switches") or {}),
            "stage": st,
            "loop": state.get("loop_count", 0),
        }
        out["best_by_domain"] = _bd
        print(f"         ◆ 本域最优更新 {_dom_fit}："
              f"loss={res['loss']:.4f} err={res['err']:.6f}")
    if _best_scope_global(state, _dom_fit):
        _g_est = _global_err_estimate(state, _dom_fit, res["err"])
        _pg = state.get("best_global_err")
        if _g_est is not None and (_pg is None or _pg >= 1e8 or _g_est < _pg):
            out["best_global_err"] = _g_est
            out["best_err"] = _g_est
            out["best_loss"] = res["loss"]
            # 完整参数快照（不是本轮 subset）——回滚时才能真的回到这个点
            out["best_params"] = dict(merged_params)
            print(f"         ★ 全局最优更新：全域估计={_g_est:.6f}"
                  f"（loss={res['loss']:.4f}）")
    elif _better_d:
        out["best_err"] = res["err"]
        # 与 best_err 保持同一点（完整参数快照）
        out["best_params"] = dict(merged_params)

    # 参数轨迹：记录本轮相对前值有变化的参数（每参数保留最近 5 个不同值）
    # 目的：让 LLM 看到“这个参数已经在哪几个值之间摆过”，避免重复摆动。
    _trail = {k: list(v) for k, v in (state.get("param_trail") or {}).items()}
    for _p, _v in merged_params.items():
        if not isinstance(_v, (int, float)):
            continue
        _h = _trail.get(_p) or []
        if _h and abs(float(_h[-1][1]) - float(_v)) <= max(abs(float(_v)), 1e-30) * 1e-9:
            continue
        _h.append((name, float(_v)))
        _trail[_p] = _h[-8:]
    out["param_trail"] = _trail
    return out


async def check_node(state: AgenticState, runtime: Runtime) -> dict:
    """Phase 4：分页误差 + 转折点。"""
    ctx = runtime.context
    mcp: McpClient = ctx["mcp"]
    print("[check ] Phase 4 · 校验")
    # 域内校验（2026-11-05）：A/B 阶段只仿真本域页——原来每轮 check 都全域
    # （IV+CV 共 19 页），CV 页约占一半仿真时间。refine/走完所有阶段时才全域。
    _stages_chk = effective_stages(state)
    _st_chk = int(state.get("stage", 0))
    _chk_dom = None
    if _st_chk < len(_stages_chk):
        _g_chk = _stages_chk[_st_chk]
        _chk_dom = {_domain_of_stage(_g_chk[0],
                                     _g_chk[1] if len(_g_chk) > 1 else None)}
    # r35：S/Pulse 是**全局视野阶段**——S 的问题可能来自 IV/CV 未收敛，
    # 且调 S 不能把 IV/CV 调崩。按 s_global_check_every 节流全域校验：
    # 全量轮 => domains=None（IV+CV+S 都仿真）；其余轮只测 S，IV/CV 用缓存。
    if _chk_dom and (_chk_dom & {"s", "pulse"}) and \
            cfg("search", "s_global_view", default=True):
        _every = max(1, int(cfg("search", "s_global_check_every", default=2)))
        _lp = int(state.get("loop_count", 0))
        if _lp % _every == 0:
            print("         [全局视图] S/Pulse 阶段：本轮全域校验（IV+CV+S）")
            _chk_dom = None
        else:
            print("         [全局视图] S/Pulse 阶段：本轮只测本域（IV/CV 用缓存）")
    if _chk_dom:
        print(f"         域内校验：{sorted(_chk_dom)}（另一域本轮不仿真）")
    agg, per = await mcp.view_pages(ctx, state.get("dataset_profile"),
                                    domains=_chk_dom)
    # ⚠️ 口径：get_view_group_error 的 error=(RMS+MAX)/2，是官方 RMS% 的上界。
    # 官方 Curve_RMSE_normalized 取 QA 报告的 RMS%（见 parse_error 注释）。
    print(f"         聚合误差（(RMS+MAX)/2，官方 RMS 的上界）={agg}")
    if per:
        print(f"         分页={per}")
    _q = state.get("qa_rmse_normalized")
    if _q is not None:
        print(f"         官方口径（QA RMS 平均）={_q:.4f}"
              f"（上界误差 {agg:.4f} 与之不同是正常的，不是矛盾）")
    # 形状：导出 .dat 并用 VM 脚本解析
    shape = {}
    model_curves = {}
    try:
        tag = f"agent1_{state.get('loop_count', 0)}"
        # 本地后端（HSPICE）：曲线由后端仿真缓存直接提供，无需 ssh 导出
        _local = getattr(mcp, "local_curves", None)
        if callable(_local):
            model_curves = dict(_local(ctx) or {})
        else:
            import subprocess
            # 逐源导出：域内校验轮只导出本域源（避免触发其他域仿真）；
            # 全域轮（_chk_dom is None）导出全部源，供全域 RMS/曲线覆盖统计。
            _all_srcs = [ctx.get("source") or "data"] + list(
                (ctx.get("extra_paths") or {}).keys())
            _sd = ctx.get("source_domains") or {}
            _srcs = [s for s in _all_srcs
                     if _chk_dom is None or _sd.get(s) in _chk_dom] or _all_srcs[:1]
            for _src in _srcs:
                _dir = f"/tmp/MeqlabProjects/{ctx['project']}/user/{tag}_{_src}"
                await mcp.call("save_sim_result", {
                    "data_source_name": _src,
                    "model_source_name": ctx["model"], "path": _dir}, timeout=300)
                r = subprocess.run([
                    "ssh", "-i", str(VM_SSH_KEY),
                    "-o", "StrictHostKeyChecking=no", f"{VM_TARGET}",
                    f"python3 /tmp/vm_shape.py {_dir}"],
                    capture_output=True, text=True, timeout=60)
                for line in (r.stdout or "").splitlines():
                    if line.startswith("CURVES "):
                        try:
                            model_curves.update(json.loads(line[7:]))
                        except Exception:
                            pass
        # IV/CV 页误差用导出曲线重算（与 MeQLab 同公式）：
        # - IV：负电流段不参与（模型 Igd 未标定）；
        # - CV：视图误差与导出曲线同源，重算以统一口径（r135 查明
        #   「视图不重算」是误判，实为 set_param 容差跳过了扰动）。
        _calc_doms = set(_chk_dom) if _chk_dom else {"iv", "cv"}
        if model_curves and (_calc_doms & {"iv", "cv"}):
            _pyper = mixed_errors_by_page(model_curves,
                                          ctx.get("data_curves") or {},
                                          ctx.get("curve_pages"))
            _pyper = {p: v for p, v in _pyper.items()
                      if _domain_of_page(p) in _calc_doms}
            if _pyper:
                per = {k: v for k, v in (per or {}).items()
                       if _domain_of_page(k) not in _calc_doms}
                per.update(_pyper)
                _pv = [float(v) for v in per.values()
                       if isinstance(v, (int, float))]
                _agg0 = agg
                if _pv:
                    agg = sum(_pv) / len(_pv)
                if _agg0 is not None:
                    print(f"         曲线重算：{sorted(_calc_doms)} 页误差 "
                          f"{_agg0:.4f} → {agg:.4f}；分页={per}")
        fv = eval_features(state.get("plan") or {}, model_curves)
        shape = {"features": fv} if fv else {}
        print(f"         模型曲线 {len(model_curves)} 条；特征求值 {len(fv)} 项")
    except Exception as e:
        print(f"         ⚠️ 形状解析失败：{e}")

    # ── r52：S 派生指标（Y/Cap/Ft/Fmax）——只在 S 阶段或全域校验轮计算，
    #    且节流（S 阶段每 2 轮一次）；不进入 fit 的每次候选评估。
    s_derive = {}
    try:
        _need_sd = (_chk_dom is None) or ("s" in (_chk_dom or set()))
        _lp_sd = int(state.get("loop_count", 0))
        if _need_sd and (_chk_dom is None or _lp_sd % 2 == 0):
            _sd = ctx.get("source_domains") or {}
            for _s, _v in (ctx.get("sources") or {}).items():
                if _sd.get(_s) != "s":
                    continue
                _data = _spar_pages(str(_v.get("data_path") or ""))
                if not _data:
                    continue
                _dir = f"/tmp/MeqlabProjects/{ctx['project']}/user/{tag}_{_s}"
                _r = subprocess.run(
                    ["ssh", "-i", str(VM_SSH_KEY),
                     "-o", "StrictHostKeyChecking=no", f"{VM_TARGET}",
                     f"find {_dir} -name '*.dat' 2>/dev/null | head -1"],
                    capture_output=True, text=True, timeout=30)
                _f = (_r.stdout or "").strip().splitlines()
                if not _f:
                    continue
                _cat = subprocess.run(
                    ["ssh", "-i", str(VM_SSH_KEY),
                     "-o", "StrictHostKeyChecking=no", f"{VM_TARGET}",
                     f"cat {_f[0]}"], capture_output=True, text=True, timeout=60)
                _model = _spar_pages_text(_cat.stdout or "")
                if not _model:
                    continue
                _pages = {}
                for _k in sorted(set(_data) & set(_model)):
                    _dm = _sp_metrics(_data[_k])
                    _mm = _sp_metrics(_model[_k])
                    _dev = {}
                    for _fk in ("cgd_lf", "cgs_lf", "cgd_5g", "cgs_5g",
                                "ft_ghz", "fmax_ghz"):
                        _dv, _mv = _dm.get(_fk), _mm.get(_fk)
                        if (isinstance(_dv, (int, float))
                                and isinstance(_mv, (int, float))
                                and abs(_dv) > 1e-30):
                            _dev[_fk] = round((_mv - _dv) / abs(_dv), 4)
                    if _dev:
                        _pages[f"{_s}:{_k}"] = _dev
                if _pages:
                    s_derive[_s] = _pages
            if s_derive:
                _allp = [(k, abs(v.get("cgd_lf", 0.0)), v)
                         for src in s_derive.values() for k, v in src.items()]
                _w = max(_allp, key=lambda x: x[1]) if _allp else None
                if _w:
                    print(f"         [S派生] 最差页 {_w[0]}："
                          f"cgd_lf={_w[2].get('cgd_lf')} "
                          f"cgs_lf={_w[2].get('cgs_lf')} "
                          f"ft={_w[2].get('ft_ghz')} fmax={_w[2].get('fmax_ghz')}")
    except Exception as _e:
        print(f"         ⚠️ S 派生指标计算失败：{type(_e).__name__}: {_e}")

    # ── 官方口径 RMS（仅候选阶段启用）──
    # 搜索阶段用免费的 get_view_group_error（(RMS+MAX)/2）；当混合误差接近
    # 收敛线（默认 ≤0.15）时切换到官方 RMS（逐页 RMSE/max|y_data|）。
    # 这样搜索不付额外导出成本，进入 QA 前的判据又是官方口径。
    # r58：IG 与 Ids-Vgs 一样，线性 + 对数**双口径都保留**：
    #   - 线性（per，来自 MeQLab 视图）用于搜索/页级门/官方 RMSE 口径；
    #   - 对数（ig_metrics + save 的 log_per_page）作为附加诊断，
    #     覆盖泄漏平台与亚阈段（IG 跨 9 个数量级，线性只反映大电流点）。
    # 不用对数替换 per——否则内部优化方向会偏离官方线性口径。
    _ig_log = log_curve_errors(model_curves, state.get("data_curves"))
    if _ig_log:
        _pmap = ctx.get("curve_pages") or {}
        _igp = {}
        for _k, _v in _ig_log.items():
            _pg = _pmap.get(_k) or _page_of_curve(_k)
            _igp.setdefault(_pg, []).append(_v)
        _igp = {p: round(sum(v) / len(v), 4) for p, v in _igp.items()}
        _ig_lin = {k: v for k, v in (per or {}).items() if "ig" in str(k).lower()}
        print(f"         [IG] 线性误差：{_ig_lin}")
        print(f"         [IG] 对数误差：{_igp}"
              f"（{len(_ig_log)} 条曲线；线性用于搜索/官方口径，对数作附加诊断）")
    # 逐曲线对数误差（Id/IG；CV 不适用）：decide 需要看到「哪一条曲线最差」
    # 而不只是分段汇总。纯 Python 计算，无额外 MCP 调用。
    _log_per_curve = log_domain_errors(model_curves, state.get("data_curves"))
    if _log_per_curve:
        _worst = sorted(_log_per_curve.items(), key=lambda kv: -kv[1])[:6]
        print("         [对数] 逐曲线 log-RMS："
              + "，".join(f"{k}={v:.4f}" for k, v in _worst))
    _vth_est = _vth_estimate(state)
    _log_metrics = log_metrics_split(model_curves, state.get("data_curves"),
                                     vth=_vth_est)
    _lsum = _log_metrics.get("summary") or {}
    if _lsum.get("n_sub") or _lsum.get("n_ig"):
        print(f"         [对数] 亚阈有效 log-RMS={_lsum.get('sub_valid_rms')}%"
              f"（底噪段 {_lsum.get('sub_floor_rms')}% 仅报告）"
              f" IG log-RMS={_lsum.get('ig_rms')}%"
              f"（附加诊断，不参与线性评分）")
    _rms_by_page = rms_errors_by_page(model_curves, ctx.get("data_curves"),
                                      page_map=ctx.get("curve_pages"))
    _rms_avg = (sum(_rms_by_page.values()) / len(_rms_by_page)
                if _rms_by_page else None)
    _cand_thr = float(cfg("search", "rms_candidate_threshold", default=0.15))
    # r49：只有全域校验轮（_chk_dom is None）才切官方 RMS；域内校验轮保持
    # 本域聚合误差，避免把未参与本轮的域混进 per/域误差。
    if (_rms_avg is not None and agg is not None and agg <= _cand_thr
            and _chk_dom is None):
        print(f"         候选阶段（混合 {agg:.4f} ≤ {_cand_thr:g}）："
              f"官方 RMS={_rms_avg:.4f} → 用 RMS")
        agg = _rms_avg
        # r55：自算 RMS 的页键（如 id_vd / Cgs）可能与 MeQLab 视图页名
        # （如 MOS_Id_Vds_Vgs / Cgs_Vds_Vgs）不同。键不一致时只切换 agg，
        # 页级门继续用视图页误差，避免同一页在两套键下比较错位。
        if not per or (set(per) & set(_rms_by_page)):
            per = _rms_by_page
        else:
            print("         （自算 RMS 页名与视图页名不一致 → 页级门保留视图页误差）")
    else:
        print(f"         搜索阶段：混合误差={agg}；官方 RMS 备查={_rms_avg}"
              f"（混合 ≤{_cand_thr:g} 时切换）")

    # 对数误差不在每轮算（开销小但会污染每轮状态）；放到 save（END 前）统一算一次。
    # r159：恢复 gm/gds 导数误差（官方 DC 细项含 gm-Vgs / gds-Vds）。
    # 纯 Python 差分、复用已导出的 model_curves，不增加 MCP/仿真调用。
    # 只作为附加诊断，不并入 err。
    deriv_per = derivative_errors(model_curves, state.get("data_curves"))
    if deriv_per:
        print("         [导数] gm/gds 相对误差："
              + "，".join(f"{k}={v:.4f}" for k, v in
                          sorted(deriv_per.items(), key=lambda kv: -kv[1])[:6]))
    cds_per = cds_errors(model_curves, state.get("data_curves"))
    if cds_per:
        print("         Cds 误差（Python 侧，|Cds| 比较）："
              + "，".join(f"{k}={v:.4f}" for k, v in list(cds_per.items())[:6]))

    # 曲线覆盖：模型没仿真的曲线，依赖它的特征必然为 None —— 必须显式说出来，
    # 否则「求值失败」看起来像表达式写错，实际是曲线不存在。
    cov = curve_coverage(state.get("data_curves"), model_curves)
    print(f"         曲线覆盖：数据 {cov['n_data']} 条 / 模型 {cov['n_model']} 条"
          + (f" / ⛔ 缺 {cov['n_missing']} 条" if cov["n_missing"] else " / ✅ 全覆盖"))
    if cov["n_missing"]:
        print(f"         缺失：{', '.join(cov['missing'][:8])}"
              + (f" …（共 {cov['n_missing']} 条）" if cov["n_missing"] > 8 else ""))
    # 本轮对 plan.features 的求值结果（数据侧 + 模型侧）
    fv_model = eval_features(state.get("plan") or {}, model_curves)
    fv_base = eval_features(state.get("plan") or {}, state.get("data_curves"))
    # 每个特征相对数据基线的偏差，用于决策记忆和前端
    fv_dev = {}
    for k, v in fv_model.items():
        b = fv_base.get(k)
        if v is not None and isinstance(b, (int, float)) and b != 0:
            fv_dev[k] = round(abs(v - b) / abs(b), 4)

    # 补齐上一轮动作的前后对比（err + 特征值）
    la = dict(state.get("last_action") or {})
    if la:
        la.update({
            "err_before": state.get("err"),
            "err_after": agg,
            "features_after": fv_model,
            "feature_dev": fv_dev,
        })
    # ── 域误差 + 页级护栏（2026-11-05，跨域提参）──
    # 页名→域分组取平均；页级护栏对比 domain_baseline（进入该域时的快照）。
    _dom_pages: dict[str, list] = {}
    for _p, _e in (per or {}).items():
        if isinstance(_e, (int, float)):
            _dom_pages.setdefault(_domain_of_page(_p), []).append(_e)
    domain_errors = {d: sum(v) / len(v) for d, v in _dom_pages.items() if v}
    if domain_errors:
        print("         域误差：" + "，".join(
            f"{d}={v:.4f}" for d, v in sorted(domain_errors.items())))
    _dom_base = state.get("domain_baseline") or {}
    _guard_ratio = float(cfg("search", "page_guard_ratio", default=1.10))
    page_guard = []
    for _p, _e in (per or {}).items():
        if not isinstance(_e, (int, float)):
            continue
        _b = (((_dom_base.get(_domain_of_page(_p)) or {}).get("pages") or {})
              .get(_p))
        if isinstance(_b, (int, float)) and _b > 0 and _e > _b * _guard_ratio:
            page_guard.append({"page": _p, "before": _b, "after": _e})
    if page_guard:
        print("         ⚠️ 页级护栏：" + "，".join(
            f"{g['page']} {g['before']:.3f}→{g['after']:.3f}"
            for g in page_guard[:6]))
    # r35：跨域护栏——S/Pulse 阶段 IV/CV 相对基线回归（>cross_domain_tol）时，
    # 写入 state 交 decide 做硬处理（回滚机制/拒绝候选）。
    # 只在全量轮（_chk_dom is None）判断，避免缓存值误报。
    cross_reg = {}
    if _chk_dom is None and _dom_base:
        _xtol = float(cfg("search", "cross_domain_tol", default=0.10))
        for _d in ("iv", "cv"):
            _b = (_dom_base.get(_d) or {}).get("avg")
            _c = domain_errors.get(_d)
            if isinstance(_b, (int, float)) and _b > 0 and \
                    isinstance(_c, (int, float)) and _c > _b * (1 + _xtol):
                cross_reg[_d] = {"before": round(float(_b), 4),
                                 "after": round(float(_c), 4)}
        if cross_reg:
            print("         ⛔ 跨域护栏（IV/CV 回归）：" + "，".join(
                f"{d} {x['before']:.3f}→{x['after']:.3f}"
                for d, x in sorted(cross_reg.items())))
        else:
            print(f"         ✅ 跨域护栏：IV/CV 未超基线 +{_xtol:.0%}")
    # 域级诊断（r24）：联调时先看最差域，再看域内最差页
    _ddom = _domain_diagnostics({**state, "per_page": per})
    if _ddom.get("worst_domain"):
        _wd = _ddom["domains"].get(_ddom["worst_domain"]) or {}
        print(f"         [domains] 最差域 {_ddom['worst_domain']}="
              f"{_wd.get('avg')}（worst={_wd.get('worst_page')}={_wd.get('worst_err')}，"
              f"gap={_ddom.get('gap')} vs {_ddom.get('second_worst')}）")
    # 页级诊断（r13/r23）：最差页 + 趋势 + 提示参数 + 残差形态，注入 decide
    _presid = page_residual_stats(model_curves, ctx.get("data_curves") or {})
    _pdiag = _page_diagnostics({**state, "per_page": per,
                                "page_residuals": _presid})
    if _pdiag:
        _w = (_pdiag.get("worst") or [{}])[0]
        _rs = _w.get("resid") or {}
        print(f"         [pages] 最差页 {_w.get('page')}={_w.get('err')}"
              f"（trend={_w.get('trend')}，resid={_rs.get('shape')}"
              f" mean={_rs.get('mean_rel')}，hint={_w.get('hint_params')}）")
    # ── 最优解口径 ─────────────────────────────
    # 本域 best 永远更新（供本域回滚/决策）；全局 best 只在
    # 「交叉验证/联调/refine/S/PIV」更新，初模阶段不跨域混用。
    _dom_now = None
    if _st_chk < len(_stages_chk):
        _g_now = _stages_chk[_st_chk]
        _dom_now = _domain_of_stage(
            _g_now[0], _g_now[1] if len(_g_now) > 1 else None)
    _bd = dict(state.get("best_by_domain") or {})
    _prev_d = _bd.get(_dom_now) if _dom_now else None
    _d_better = bool(_dom_now and isinstance(agg, (int, float))
                     and (_prev_d is None or _prev_d.get("err") is None
                          or agg < _prev_d["err"]))
    if _d_better:
        _bd[_dom_now] = {
            "err": agg,
            "loss": state.get("fit_loss"),
            "params": dict(state.get("params") or {}),
            "switches": dict(state.get("switches") or {}),
            "stage": _st_chk,
            "loop": state.get("loop_count", 0),
        }
        print(f"         ◆ 本域最优更新 {_dom_now}：err={agg:.6f}"
              f"（stage {_st_chk}）")
    _best_upd = {}
    if _best_scope_global(state, _dom_now):
        _g_est = _global_err_estimate(state, _dom_now, agg)
        _prev_g = state.get("best_global_err")
        if _g_est is not None and (_prev_g is None or _prev_g >= 1e8
                                   or _g_est < _prev_g):
            _best_upd = {
                "best_global_err": _g_est,
                "best_err": _g_est,
                "best_loss": state.get("fit_loss"),
                "best_params": dict(state.get("params") or {}),
            }
            print(f"         ★ 全局最优更新：全域估计={_g_est:.6f}"
                  f"（{_dom_now} 本轮 {agg:.4f}）")
    elif _d_better:
        # 初模：历史最好只在本域内可比；best_params 必须同步为该点参数，
        # 否则 best_err 与 best_params 脱节（回滚会恢复到参数对不上的旧点）。
        _best_upd = {"best_err": agg,
                     "best_params": dict(state.get("params") or {})}
    out = {
        # 误差分层（2026-11-05 r5）：err/err_stage 都是本域（L1/L2）误差；
        # err_global 由全局 check（QA 前/域 gate）单独写入，禁止混用。
        "err": agg, "err_stage": agg,
        "per_page": per, "shape": shape,
        "domain_errors": domain_errors,
        "domain_diagnostics": _ddom,
        "cross_domain_regression": cross_reg,
        "s_derive": s_derive,
        "ig_metrics": _ig_log,
        "log_metrics": _log_metrics,
        "log_per_page": _log_per_curve,
        "page_guard_violations": page_guard,
        "page_diagnostics": _pdiag,
        "page_residuals": _presid,
        # 一阶导数误差（gm / gds；不并入 err）
        "deriv_per_page": deriv_per,
        # Cds 误差（Python 侧；MeQLab 的 Cds 视图不可信）
        "cds_per_page": cds_per,
        # 分页误差历史：看每页是在变好还是变差，而不是只有当前快照
        "per_page_history": [{"round": state.get("loop_count", 0), "per": per}],
        "model_curves": model_curves,
        "curve_coverage": cov,
        "feature_values": fv_model,
        "feature_baseline": fv_base,
        "loop_count": state.get("loop_count", 0) + 1,
        "best_by_domain": _bd,
        **_best_upd,
        "last_action": la,
        # ⛔ 已删 顶层 feature_dev / shape_history（死字段，2026-10-28）。
        # ✅ feature_baseline 于 2026-10-30 恢复：WebUI 状态栏要显示「模型值 / 数据基线」，
        #    当初只查了 Python 侧的 state.get，漏了前端 JS 的读取 —— 属于误删。
        # 原注释：
        #    fv_base/fv_dev 仍作局部变量用于算偏离与决策记录，但三者作为 state 字段无人读取
    }
    # 把上一轮的决定与本轮结果配对，形成一条完整的决策记忆
    pending = state.get("pending_decision")
    if pending:
        _v = _verdict((pending.get("observed") or {}).get("err"), agg)
        out["decisions"] = [{
            **pending,
            "result": {"err": agg, "features": fv_model, "feature_dev": fv_dev},
            "verdict": _v,
        }]
        out["pending_decision"] = None
        # 失败/无改善的尝试：连同参数变化一起记下来，避免 LLM 重复踩坑
        if _v in ("worse", "flat"):
            _la = state.get("last_action") or {}
            out["failed_attempts"] = [{
                "stage": _la.get("stage_name"),
                "params_after": _la.get("params_after"),
                "search": _la.get("search"),
                "verdict": _v,
                "err": agg,
                "reason": str(pending.get("reason") or "")[:120],
            }]
    # 供 WebUI 实时读取：正式快照只在 save 阶段写一次，运行中状态栏会一直是旧值
    _dump_live({**state, **out}, ctx)

    # 护栏全通过 → 记为安全点。回滚目标与参数名无关，plan 换参数组也照样工作。
    # ⚠️ 必须用【本轮】导出的 model_curves（局部变量），不能用 state 里的旧值，
    #    否则安全点判定会比实际曲线晚一轮。
    g_res = eval_guardrails(
        state.get("plan") or {},
        model_curves=model_curves,
        data_curves=state.get("data_curves"))
    hard_all = [g for g in g_res if g.get("severity") == "hard"]
    hard_bad = [g for g in hard_all if g.get("status") == "violated"]
    hard_evaluated = [g for g in hard_all if g.get("status") in ("pass", "violated")]
    # 定义了 hard 护栏却一条都算不出来 → 不能把当前点当安全点（可能是坏点）
    if g_res and not hard_bad and (not hard_all or hard_evaluated):
        # 安全点必须来自模型实测：state.params 可能滞后于 setp，
        # 回滚到「记忆里的安全点」而模型实际不同 → 回滚无效（iv_step12 失配链）。
        snap = {}
        for k, v in (state.get("params") or {}).items():
            if v is None:
                continue
            try:
                _v = await mcp.getp(ctx, k)
            except Exception:
                _v = None
            snap[k] = float(_v) if _v is not None else v
        if snap:
            out["safe_snapshot"] = snap
            print(f"         安全点已更新（{len(snap)} 个参数，护栏全部通过，模型实测）")

    # ── 人读摘要：误差、最差页、特征覆盖、护栏 ──
    _worst = max(per.items(), key=lambda kv: kv[1]) if per else None
    _fv = [v for v in fv_model.values() if v is not None]
    _bad = [g.get("name") for g in g_res if g.get("status") == "violated"]
    _unev = [g.get("name") for g in g_res if g.get("status") == "unevaluated"]
    print(f"[摘要] 校验：聚合 {agg if agg is None else round(agg,4)}"
          + (f"｜最差页 {_worst[0]}={_worst[1]:.4f}" if _worst else "")
          + f"｜特征 {len(_fv)}/{len(fv_model)} 有值"
          + (f"｜护栏违反 {','.join(_bad)}" if _bad else "｜护栏通过")
          + (f"｜未求值 {len(_unev)} 条" if _unev else ""))
    return out

