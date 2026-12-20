# -*- coding: utf-8 -*-
"""节点：decide（从 agentic_gan.py 拆出，行为不变）。"""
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


async def decide_node(state: AgenticState, runtime: Runtime) -> dict:
    """Phase 4 决策（B 类：LLM）。

    输入数值 + 形状 + 历史；输出 action/target_stage/reason。
    LLM 调用失败时回退到确定性规则。
    """
    ctx = runtime.context
    mcp: McpClient = ctx["mcp"]
    st = state.get("stage", 0)
    # ── 人工控制通道（WebUI / 文件）：暂停或停止并交付 best ──
    _ctrl = _consume_control()
    if _ctrl.get("action") == "pause":
        print("[control] 人工暂停：live/state 已落盘")
        raise SystemExit(0)
    if _ctrl.get("action") == "stop_best":
        _bp = state.get("best_params") or {}
        for _k, _v in _bp.items():
            if _v is not None:
                await mcp.setp(ctx, _k, _v)
        print(f"[control] 人工停止：交付历史最优 best_err={state.get('best_err')}"
              f"（{len(_bp)} 个参数）")
        return {"next_action": "qa", "stage": st, "params": _bp or state.get("params"),
                "qa_forced": True}
    # switch 预算按「开张次数」全局累计（state.switch_count），不能用 trial.rounds：
    # trial 每换一次机制假设就归零，会导致预算永远用不完。
    sw_used = int(state.get("switch_count", 0))
    _trial_rounds = int((state.get("switch_trial") or {}).get("rounds", 0))
    print(f"[decide] 预算：rollback {state.get('rollback_count', 0)}/{BUDGET['rollback']}"
          f"  reinit {state.get('reinit_count', 0)}/{BUDGET['reinit']}"
          f"  switch {sw_used}/{BUDGET['switch']}"
          f"（当前试验探索 {_trial_rounds}/{_EXPLORE_MAX}）"
          f"  qa {state.get('qa_retry', 0)}/{BUDGET['qa']}")

    # ── 域回检（2026-11-05，跨域提参）──
    # 首次：把当前各域误差记为基线（连同逐页误差，供 check 的页级护栏用）；
    # 之后：与基线比较，恶化超过 feedback_tol 的域写入 domain_feedback（注入 LLM）。
    domain_base = dict(state.get("domain_baseline") or {})
    domain_cur = state.get("domain_errors") or {}
    domain_feedback = {}
    if domain_cur:
        _per_now = state.get("per_page") or {}
        # r47：按域补记基线——初模阶段基线只含主域，进入新域（CV/S/Pulse）时
        # 用该域首轮 check 的结果补记，再做跨域恶化比较。
        _just_added = set()
        for d, v in domain_cur.items():
            if d not in domain_base:
                domain_base[d] = {
                    "avg": v,
                    "pages": {p: e for p, e in _per_now.items()
                              if _domain_of_page(p) == d}}
                _just_added.add(d)
        if _just_added:
            print("[decide] 域基线补充：" + "，".join(
                f"{d}={domain_cur[d]:.4f}" for d in sorted(_just_added)))
        _tol = float(cfg("search", "feedback_tol", default=0.02))
        for d, v in domain_cur.items():
            if d in _just_added:
                continue
            # r165：页口径必须可比。基线可能来自旧版本的合并页
            # （`Id_Vg`），当前已拆成 `Id_Vg@vds=*`——直接比会把
            # 口径变化误报成“跨域恶化”（实测 iv 0.081→0.202）。
            _b_pages = set((domain_base.get(d) or {}).get("pages") or {})
            _c_pages = {p for p in _per_now if _domain_of_page(p) == d}
            if _b_pages and _c_pages and not (_b_pages & _c_pages):
                print(f"[feedback] 跳过 {d}：基线页口径与当前不一致"
                      f"（基线 {sorted(_b_pages)[:2]}… / 当前 {sorted(_c_pages)[:2]}…）")
                continue
            b = (domain_base.get(d) or {}).get("avg")
            if isinstance(b, (int, float)) and b > 0 and v > b + _tol:
                domain_feedback[d] = {"before": round(b, 4),
                                      "after": round(v, 4)}
        if domain_feedback:
            print("[feedback] 跨域恶化：" + "，".join(
                f"{d} {x['before']:.3f}→{x['after']:.3f}"
                for d, x in sorted(domain_feedback.items())))

    # ── 阶段 C：交叉验证（2026-11-05）──
    # 域切换时对两个域做同一扰动的敏感性分类（C1）+ 双域冲突对的联合小网格（C2）。
    # 单边敏感参数：另一域妥协；双域敏感参数：联合找折中。
    # 开关 search.cross_validate；只在「进入新域」时做一次，避免每轮开销。
    _cur_dom = None
    _stages_cv = effective_stages(state)
    if st < len(_stages_cv):
        _cur_dom = _domain_of_stage(_stages_cv[st][0],
                                    _stages_cv[st][1] if len(_stages_cv[st]) > 1 else None)
    _last_dom = state.get("last_domain")
    if (cfg("search", "cross_validate", default=True) and _cur_dom
            and _last_dom and _cur_dom != _last_dom
            and len({_domain_of_stage(s[0], s[1] if len(s) > 1 else None)
                     for s in _stages_cv}) >= 2):
        print(f"[decide] 🔀 域切换 {_last_dom} → {_cur_dom}：交叉验证")
        _xcv = await cross_validate(
            mcp, ctx, state,
            domains=tuple(dict.fromkeys([_last_dom, _cur_dom])))
        _both = [p for p, r in (_xcv.get("sens") or {}).items()
                 if r.get("class") == "both"]
        _one = [f"{p}→{r.get('class')}" for p, r in (_xcv.get("sens") or {}).items()
                if r.get("class") not in (None, "both", "none")]
        if _both:
            print(f"[decide]   双域敏感：{_both}（方向冲突需联合）")
            domain_feedback["_both_sensitive"] = _both
        if _one:
            print(f"[decide]   单边敏感（另一域妥协）：{_one}")
            domain_feedback["_one_sided"] = _one
    # 域基线改为「进入某域时快照该域」（2026-11-05）：原来只在第一次 decide
    # 记录整体基线，参照点太早；逐域进入时记录才能判断“本域是否被拖坏”。
    if _cur_dom and _cur_dom not in domain_base and domain_cur.get(_cur_dom) is not None:
        _pn = state.get("per_page") or {}
        domain_base[_cur_dom] = {
            "avg": domain_cur[_cur_dom],
            "pages": {p: e for p, e in _pn.items() if _domain_of_page(p) == _cur_dom}}
        print(f"[decide] 域基线记录 {_cur_dom}="
              f"{domain_cur[_cur_dom]:.4f}（{len(domain_base[_cur_dom]['pages'])} 页）")
    err = state.get("err")
    # 收敛线：plan 依数据给出，config 兜底。
    # ⚠️ 收敛线作用于混合误差 (RMS+MAX)/2；官方 RMS ≈ 该值 ×0.87，
    # 故下限 0.12 对应官方约 0.10。plan 给出更严的值（如 0.01）时抬到下限，
    # 避免在混合口径下过早认为「已达标」或反复空转。
    conv = (state.get("plan") or {}).get("converged_pct")
    if not isinstance(conv, (int, float)) or conv <= 0:
        conv = float(cfg("search", "converged_pct", default=0.01))
    conv = max(float(conv), float(cfg("search", "converged_floor", default=0.12)))
    shape = state.get("shape", {})
    hist = [h for h in state.get("history", []) if isinstance(h, (int, float))]

    # 阶段表与 fit 用同一份（plan.stage_order 优先），否则编号对不上
    stages_now = effective_stages(state)
    stage_names = [x[0] for x in stages_now]

    # refine（全局微调）已执行：fit 对 st=len(stages) 的那次调用完成 → 直接进 QA
    if st >= len(stages_now):
        print("[decide] refine 完成 → QA")
        return {
            "stage": st,
            "fingerprints": state.get("fingerprints") or [],
            "history": [err] if isinstance(err, (int, float)) else [],
            "next_action": "qa",
            "refine_done": True,
            "visited_stages": state.get("visited_stages") or [],
            "switches": state.get("switches") or {},
            "status": "done",
        }

    # ⭐ 轮数硬上限（2026-11-02）。以前这个判断排在开关试验判定之后，而
    # 探索轮/回滚都走早返回 → 上限只在「走到 LLM」的轮次才生效
    # （iv_step9 实测：上限 12，实际触发在 16/22/28）。
    # 放在 refine 检查之后：refine 是最后一次全局微调，不该被硬上限吞掉。
    loops = state.get("loop_count", 0)
    loop_limit = int(cfg("loop_limit", default=100))
    if loops >= loop_limit:
        print(f"[decide] ⛔ 轮数上限 {loops}/{loop_limit} → 直接进入 QA")
        # 交付前必须恢复历史最优：硬停止时当前点可能正在一次失败的机制试验里
        # （iv_step10 实测：当前 0.3490，best 0.2578，最终却交付了 0.3490）。
        _bp = state.get("best_params")
        if _bp:
            _cur = state.get("params") or {}
            if any(abs(float(v) - float(_cur.get(k, v))) > 1e-12
                   for k, v in _bp.items() if v is not None):
                for k, v in _bp.items():
                    if v is not None:
                        await mcp.setp(ctx, k, v)
                print(f"[decide] ⭐ 恢复历史最优参数（best_err="
                      f"{state.get('best_err')}）后再进 QA")
        return {
            "stage": st,
            "fingerprints": state.get("fingerprints") or [],
            "history": [err] if isinstance(err, (int, float)) else [],
            "next_action": "qa",
            "refine_done": True,          # 硬停止：QA 失败也不再回 fit 空转
            "switch_trial": {},
            "visited_stages": state.get("visited_stages") or [],
            "switches": state.get("switches") or {},
            "status": "done",
        }

    # ── 开关试验：开关 → 配套参数探索（≤5 轮）→ 判定 ──
    # 2026-11-01：不能“爆炸就回滚”——开关只是通路，幅度由配套参数决定
    # （fp1mod→lfp1/dfp1/vofffp1；gatemod→igsdio/igddio）。先给配套参数
    # 最多 5 轮机会，仍爆炸才回滚。
    trial = state.get("switch_trial") or {}
    # 两种试验都走这条判定：改了开关（before 非空）或只给了配套参数（explore 非空）
    if trial and (trial.get("before") or trial.get("explore")
                  or trial.get("before_params")):
        changed = [k for k, v in (state.get("switches") or {}).items()
                   if k in (trial.get("before") or {}) and v != trial["before"][k]]
        e0 = trial.get("err")
        explore = [p for p in (trial.get("explore") or []) if bounds_for(p)]
        rounds = int(trial.get("rounds", 0))
        nums = isinstance(err, (int, float)) and isinstance(e0, (int, float))
        exploded = nums and err > max(2.0 * abs(e0), abs(e0) + 0.05)
        # 补充回滚线（2026-11-05）：配套参数/开关试验后误差恶化 >50% 直接回滚。
        # 原来只有 2 倍阈值，内部实验 实测恶化 94.5%（0.2514→0.489）刚好卡在
        # 0.5028 之下被漏过，导致 cgdo/cgdl 被清零还被“接受”。
        worsened = nums and err > abs(e0) * 1.5
        improved = nums and err < abs(e0) * 0.95

        _hypo = str(trial.get("hypothesis") or "")[:80]

        def _trial_pending(kind: str, note: str) -> dict:
            """早返回的试验轮也要写决策记忆。
            否则探索轮在 recent_decisions / failed_attempts 里完全隐形，
            LLM 只能看到误差变了、不知道属于哪次机制试验（iv_step9 的 5 轮黑箱）。"""
            return {
                "round": state.get("loop_count", 0),
                "stage": st,
                "observed": {"err": err, "features": state.get("feature_values") or {}},
                "action": kind,
                "reason": note[:500],
                # 保留开张时的预期：回看时才能对照「预期 vs 实际」
                "expectation": str(trial.get("expectation") or "")[:160],
                "evidence": "",
                "diagnosis": "",
            }

        async def _switch_rollback():
            # 开关与配套参数都要恢复：只恢复开关会留下一个"开着的效应+错初值"
            for k, v in (trial.get("before") or {}).items():
                await mcp.setp(ctx, k, v)
            _rbp = trial.get("before_params") or {}
            # 回滚到【本域】最优（初模阶段跨域 err 不可比）。
            # 旧版用全局 best：IV 的 0.1124 永远小于 CV 的 0.6432，CV 试验
            # 失败就回滚到 IV 参数、把 cgdo/cgdl/cgso/vdsatcv 清回初值
            # （CV 0.64 回滚后变 6.58）。
            _trial_dom = None
            _stages_rb = effective_stages(state)
            if 0 <= st < len(_stages_rb):
                _gs_rb = _stages_rb[st]
                _trial_dom = _domain_of_stage(
                    _gs_rb[0], _gs_rb[1] if len(_gs_rb) > 1 else None)
            _db = (state.get("best_by_domain") or {}).get(_trial_dom) or {}
            _best = _db.get("params") or {}
            _be = _db.get("err")
            # 试验前的当前点可能已被之前的搜索污染（劣于本域最优）。
            # 失败回滚的目标取两者中更好的：本域 best 明显更优（<95%）就用它，
            # 否则回到试验前快照（保持"撤销本次实验"的语义）。
            _use_best = (bool(_best) and isinstance(_be, (int, float))
                         and isinstance(e0, (int, float)) and _be < e0 * 0.95)
            _restored = {}
            if _use_best:
                for k, v in _best.items():
                    if v is not None:
                        await mcp.setp(ctx, k, v)
                        _restored[k] = v
                print(f"[decide] ⭐ 试验前点({e0:.4f})劣于历史最优({_be:.4f})"
                      f" → 回滚到 best")
            else:
                for k, v in _rbp.items():
                    if v is not None:
                        await mcp.setp(ctx, k, v)
                        _restored[k] = v
            _rb = changed or sorted(_rbp)
            _rb_txt = _rb if len(_rb) <= 6 else f"{len(_rb)} 个参数（整份快照）"
            print(f"[decide] ⛔ 机制试验失败（{e0:.4f} → {err:.4f}，"
                  f"探索 {rounds} 轮）→ 回滚 {_rb_txt}")
            return {
                "stage": st,
                "fingerprints": state.get("fingerprints") or [],
                "history": [err] if isinstance(err, (int, float)) else [],
                "next_action": "check",
                "switch_trial": {},
                # 回滚后的参数同步到 state，避免 state.params 与模型实际值脱节
                # （否则下一次试验的 before_params 读到的又是旧点）。
                "params": {**(state.get("params") or {}), **_restored},
                "switches": {**(state.get("switches") or {}),
                             **{k: trial["before"][k] for k in changed}},
                # 回滚本身也进决策记忆：LLM 需要知道「哪条假设被证伪了」
                "pending_decision": _trial_pending(
                    "trial_rollback",
                    f"机制试验失败回滚（起点 {e0} → {err}，探索 {rounds} 轮）：{_hypo}"),
                "status": "running",
            }

        if worsened and not improved:
            # 恶化 >50%：即使还在探索轮也直接回滚（探索已经明确走反了）。
            # 内部实验：配套参数 + fit 把误差 0.2514→0.489，靠 2× 阈值漏过。
            print(f"[decide] ⛔ 试验后误差恶化 {e0:.4f}→{err:.4f}"
                  f"（+{(err / abs(e0) - 1) * 100:.0f}%）→ 回滚")
            return await _switch_rollback()
        if changed and improved:
            print(f"[decide] ✅ 开关试验有效（{e0:.4f} → {err:.4f}）→ 保留 {changed}")
        elif not changed and improved:
            print(f"[decide] ✅ 配套参数探索有效（{e0:.4f} → {err:.4f}）→ 保留设置")
        elif not changed and explore and rounds < _EXPLORE_MAX:
            print(f"[decide] 🔧 配套参数探索 {rounds + 1}/{_EXPLORE_MAX}（假设："
                  f"{str(trial.get('hypothesis') or '')[:50]}）→ fit")
            return {
                "stage": st,
                "fingerprints": state.get("fingerprints") or [],
                "history": [err] if isinstance(err, (int, float)) else [],
                "next_action": "fit",
                "switch_trial": {**trial, "rounds": rounds},
                "pending_decision": _trial_pending(
                    "trial_explore",
                    f"机制试验探索 {rounds + 1}/{_EXPLORE_MAX} 轮：{_hypo}"),
                "status": "running",
            }
        elif not changed and explore and rounds >= _EXPLORE_MAX and not improved:
            return await _switch_rollback()
        elif changed and not explore and exploded:
            comp = _switch_companions(changed)
            if comp:
                print(f"[decide] 🔧 开关 {changed} 爆炸，先试配套参数：{comp}")
                return {
                    "stage": st,
                    "fingerprints": state.get("fingerprints") or [],
                    "history": [err] if isinstance(err, (int, float)) else [],
                    "next_action": "fit",
                    "switch_trial": {**trial, "explore": comp, "rounds": 0},
                    "pending_decision": _trial_pending(
                        "trial_explore",
                        f"开关 {changed} 爆炸，补配套参数后探索：{_hypo}"),
                    "status": "running",
                }
            return await _switch_rollback()
        elif changed and explore and rounds < _EXPLORE_MAX:
            print(f"[decide] 🔧 开关 {changed} 配套参数探索 "
                  f"{rounds + 1}/{_EXPLORE_MAX} → fit")
            return {
                "stage": st,
                "fingerprints": state.get("fingerprints") or [],
                "history": [err] if isinstance(err, (int, float)) else [],
                "next_action": "fit",
                "switch_trial": {**trial, "rounds": rounds},
                "pending_decision": _trial_pending(
                    "trial_explore",
                    f"开关 {changed} 配套探索 {rounds + 1}/{_EXPLORE_MAX} 轮：{_hypo}"),
                "status": "running",
            }
        elif changed and explore and rounds >= _EXPLORE_MAX and not improved:
            return await _switch_rollback()
    stage_table = "; ".join(
        f"{i}={n}({','.join(ps)})" for i, (n, ps) in enumerate(stages_now))

    # 流程内记忆：最近 3 条已完成决策（含代码判定的 verdict）
    # 分层决策记忆（2026-11-02）：最近 6 条完整，7–20 条只留骨架。
    # 直接 20 条完整约 +10k tokens/轮，会把当前状态挤出注意力；
    # 分层后记忆翻倍多、token 基本不变。
    _d_all = list(state.get("decisions") or [])
    _d_full = _d_all[-6:]
    _d_old = [{**{k: d.get(k) for k in ("round", "stage", "action", "verdict")},
               "reason": str(d.get("reason") or "")[:120]}
              for d in _d_all[-20:-6]]
    recent_decisions = _d_old + _d_full
    if len(recent_decisions) > 6:
        print(f"[decide] 🧠 决策记忆 {len(recent_decisions)} 条"
              f"（完整 {len(_d_full)} + 骨架 {len(_d_old)}）")

    # 失败尝试：同一次机制试验的探索轮彼此高度重复（同一 hypothesis 连跑 5 轮），
    # 连续出现时只保留最新一条，再按 20 条截断（原 10 条）。
    _fa_all = list(state.get("failed_attempts") or [])
    _fa = []
    _prev_trial = False
    for _f in _fa_all:
        _r = str(_f.get("reason") or "")
        _is_trial = any(_t in _r for _t in
                        ("机制试验探索", "配套探索", "补配套参数后探索"))
        if _is_trial and _prev_trial and _fa:
            _fa[-1] = _f                  # 覆盖上一条，保留最新探索轮
        else:
            _fa.append(_f)
        _prev_trial = _is_trial
    _failed_brief = _fa[-20:]
    pending_decision = state.get("pending_decision")

    # 指纹与计数（确定性部分）
    fp = hashlib.sha256(json.dumps({
        "err": round(err or 0, 3),
        # 指纹用 plan.features 的求值结果，而不是任何预定义指标
        "feat": {k: round(v, 4)
                 for k, v in (state.get("feature_values") or {}).items()
                 if isinstance(v, (int, float))},
        "stage": st,
    }, sort_keys=True).encode()).hexdigest()[:8]
    fps = state.get("fingerprints", []) + [fp]

    if ctx.get("dry"):
        print("[decide] dry 模式：跳过 LLM，直接进入 QA")
        return {"stage": st, "fingerprints": fps, "history": [err],
                "next_action": "qa", "status": "done"}

    # ── 组装给 LLM 的上下文：参数 / J 三项指标 / 上轮动作 / 开局规划 ──
    params_now = state.get("params") or {}
    proj = state.get("jac_proj") or {}

    jac_summary = {}
    blocks = (state.get("dataset_profile") or {}).get("vector_blocks") or []

    def _by_block(col):
        """把 J 的列按数据块切开，求「每维平均敏感度」。

        模型侧只导出有电流的列，向量比 profile 声明的小，
        所以按「实际长度 / 声明长度」等比缩放各块的偏移。
        """
        out = {}
        total = (blocks[-1]["offset"] + blocks[-1]["length"]) if blocks else 0
        scale = (len(col) / total) if total else 1.0
        for b in blocks:
            lo = int(b["offset"] * scale)
            hi = int((b["offset"] + b["length"]) * scale)
            seg = col[lo:hi]
            if seg:
                out[b["page"]] = round(_norm(seg) / math.sqrt(len(seg)), 4)
        return out

    for gname, cached in (state.get("jacobian_cache") or {}).items():
        jr = cached.get("J") or {}
        cur_vals = cached.get("cur") or {}
        norms = cached.get("norms") or {}
        jac_summary[gname] = {
            k: {
                "norm": round(norms.get(k) or _norm(v), 4),
                "proj": round(proj.get(k, 0.0), 4),
                # 不定方向 → reach 取双向最大值
                "reach": round(param_reach(k, cur_vals.get(k)), 3),
                "by_block": _by_block(v),
            }
            for k, v in jr.items() if v
        }

    # 目标：就是 plan 自己写的 objective.terms（和搜索打分同源）
    obj_terms = ((state.get("plan") or {}).get("objective") or {}).get("terms") or []

    # 护栏求值：当前模型值 vs 数据侧基线（plan 定义判据，代码执行）
    guardrails_eval = eval_guardrails(
        state.get("plan") or {},
        model_curves=state.get("model_curves"),
        data_curves=state.get("data_curves"))

    # 特征偏离排序（模型 vs 数据基线）：告诉 LLM 剩余误差该归谁
    fv_map = state.get("feature_values") or {}
    fb_map = state.get("feature_baseline") or {}
    f2p = (state.get("plan") or {}).get("feature_to_param") or []
    pmap = {}
    for it in f2p:
        if isinstance(it, dict) and it.get("feature"):
            pmap.setdefault(it["feature"], [])
            for p in (it.get("params") or []):
                if p not in pmap[it["feature"]]:
                    pmap[it["feature"]].append(p)
    _devs = []
    for k, v in fv_map.items():
        b = fb_map.get(k)
        if isinstance(v, (int, float)) and isinstance(b, (int, float)) and abs(b) > 1e-12:
            _devs.append((abs(v - b) / abs(b), k, v, b))
    _devs.sort(reverse=True)
    feature_dev = [
        {"feature": k, "dev": round(d, 3),
         "model": f"{v:.4g}", "data": f"{b:.4g}",
         "params": pmap.get(k, [])}
        for d, k, v, b in _devs[:5]
    ]
    # ── 偏离特征的机制提示（来自方程库，帮助归因；不是硬规则）──
    _eqs = {}
    try:
        _eqp = (pathlib.Path(__file__).resolve().parent
                / "knowledge" / "equations.json")
        _eqs = (json.loads(_eqp.read_text(encoding="utf-8"))
                .get("equations") or {})
    except Exception:
        _eqs = {}
    _mech_lines = []
    for _fd in feature_dev[:5]:
        _ps = [p for p in (_fd.get("params") or [])][:4]
        _notes = []
        for _p in _ps:
            for _ent in (_eqs.get(_p) or []):
                _mech = str(_ent.get("mechanism") or "").strip()
                if not _mech:
                    continue
                _cou = [x for x in (_ent.get("couples") or []) if x != _p][:6]
                _line = f"{_p}：{_mech}"
                if _cou:
                    _line += f"（耦合：{', '.join(_cou)}）"
                _notes.append(_line)
                break
        if _notes:
            _mech_lines.append(
                f"- {_fd.get('feature')}（dev={_fd.get('dev')}，"
                f"候选参数：{_ps or '无'}）：" + "；".join(_notes[:4]))
    mechanism_hints = ("\n".join(_mech_lines) if _mech_lines
                       else "（无可用方程条目）")

    # scan 结果注入 LLM（2026-11-05 补 base/best）：
    # 只给 delta 时 LLM 分不清「真没空间」和「基准很差、步长不够」——
    # S2 旧版 u0+rsc 在 err=0.76 的初值上只扫出 +0.6%，被判无效，而实际需要 ×10。
    # 给绝对误差后 LLM 可以结合 _scan_at_err 判断是否值得 custom_stage / 量级跳。
    scan_brief = {
        k: {"effective": r.get("effective"),
            "delta": round(float(r.get("delta") or 0), 3),
            "base_loss": (round(float(r["base_loss"]), 3)
                          if isinstance(r.get("base_loss"), (int, float)) else None),
            "best_loss": (round(float(r["best_loss"]), 3)
                          if isinstance(r.get("best_loss"), (int, float)) else None),
            "direction": r.get("direction"),
            "step_frac": r.get("step_frac")}
        for k, r in (state.get("coupling_scan") or {}).items()
        if isinstance(r, dict) and not str(k).startswith("_")
    }
    if scan_brief:
        _at_err = (state.get("coupling_scan") or {}).get("_at_err")
        scan_brief["_scan_at_err"] = (round(float(_at_err), 3)
                                      if isinstance(_at_err, (int, float)) else None)

    # ── 初值健康度：与具体参数无关，只描述「模型离数据有多远」 ──
    _norms = []
    for _rec in (state.get("jacobian_cache") or {}).values():
        for _v in ((_rec or {}).get("norms") or {}).values():
            if isinstance(_v, (int, float)):
                _norms.append(abs(float(_v)))
    _jac_max = max(_norms) if _norms else 0.0
    _err_sens = 0.0
    if len(hist) >= 2 and hist[-2]:
        _err_sens = abs(hist[-1] - hist[-2]) / max(abs(hist[-2]), 1e-12)
    _nan_views = sum(1 for _v in (state.get("per_page") or {}).values()
                     if isinstance(_v, float) and math.isnan(_v))
    _ratios = []
    for _k, _v in (state.get("feature_values") or {}).items():
        _b = (state.get("feature_baseline") or {}).get(_k)
        if isinstance(_v, (int, float)) and isinstance(_b, (int, float)) \
                and abs(_b) > 1e-12:
            _ratios.append(abs(float(_v)) / abs(_b))
    _ratios.sort()
    _med_ratio = _ratios[len(_ratios) // 2] if _ratios else None
    init_health = (
        f"jac_max={_jac_max:.3g}  err_sens={_err_sens*100:.2f}%  "
        f"nan_views={_nan_views}  特征比中位数="
        f"{('%.3g' % _med_ratio) if _med_ratio is not None else '—'}  "
        f"reinit 已用 {state.get('reinit_count', 0)}/3 次")

    # ── 曲线对比摘要：误差最大的 2 页，0.5V 步长，数据 vs 模型 ──
    # LLM 只看到 SS/峰值/分页误差时只能猜方向（实测把 nfactor 偏小说成偏大），
    # 这里直接给形状，让它看到“模型在 -4 才开启、数据在 -2.5 开启”。
    _cc = []
    _dc = state.get("data_curves") or {}
    _mc = state.get("model_curves") or {}
    _worst_pages = sorted((state.get("per_page") or {}).items(),
                          key=lambda kv: -float(kv[1] or 0))[:2]
    for _pg, _pe in _worst_pages:
        _key = None
        _m = re.match(r"Id_Vg@vds=([\d.]+)", str(_pg))
        if _m:
            _key = f"Id@vds={float(_m.group(1)):g}"
        elif str(_pg) == "id_vd":
            _key = "id_vd@vgs=0"
        if not _key or _key not in _dc:
            continue
        _dp = {round(float(x), 2): float(y) for x, y in (_dc.get(_key) or [])}
        _mp = {round(float(x), 2): float(y) for x, y in (_mc.get(_key) or [])}
        _xs = sorted(set(_dp) & set(_mp))
        if not _xs:
            continue
        _pick = [x for x in _xs
                 if abs((x - _xs[0]) / 0.5 - round((x - _xs[0]) / 0.5)) < 0.26][:12]
        if not _pick:
            _pick = _xs[:12]
        _cc.append(f"{_key}（分页误差 {float(_pe):.3f}）")
        _cc.append("  x   : " + " ".join(f"{x:7.1f}" for x in _pick))
        _cc.append("  数据: " + " ".join(f"{_dp[x]:7.2e}" for x in _pick))
        _cc.append("  模型: " + " ".join(f"{_mp[x]:7.2e}" for x in _pick))
    curve_compare = "\n".join(_cc) if _cc else "（无可用曲线）"

    # ── 停滞证据：只提供给 LLM，不强制改动作（2026-11-01 重构）──
    _st_dead, _st_flat, _st_fp = False, 0, False
    _unvisited_cand = []
    try:
        _cur_params = stages_now[st][1] if st < len(stages_now) else []
        _cached_cur = (state.get("jacobian_cache") or {}).get(
            stage_names[st] if st < len(stage_names) else "") or {}
        _norms_cur = _cached_cur.get("norms") or {}
        _st_dead = bool(_cur_params) and all(
            abs(float(_norms_cur.get(_p, 0.0))) < 1e-4 for _p in _cur_params)
        _flat_tol = float(cfg("memory", "flat_tol", default=0.01))
        for _i in range(len(hist) - 1, 0, -1):
            if hist[_i - 1] > 0 and (hist[_i - 1] - hist[_i]) / hist[_i - 1] < _flat_tol:
                _st_flat += 1
            else:
                break
    except Exception:
        pass
    _fps_prev = state.get("fingerprints", [])
    _st_fp = bool(_fps_prev and _fps_prev[-1] == fp)
    # 未访问阶段 + 对应特征偏离（供 LLM 判断是否该回访）
    _f2p_raw = (state.get("plan") or {}).get("feature_to_param") or []
    _feat_params = {}
    for _it in _f2p_raw:
        if isinstance(_it, dict) and _it.get("feature"):
            _feat_params[_it["feature"]] = list(_it.get("params") or [])
    # 所有阶段（含已访问）：标出访问次数与该阶段映射特征的最大偏离。
    # 只看“未访问”会让已访问但没修好的阶段（如 voff）从证据里消失。
    _visited_all = list(state.get("visited_stages") or [])
    _stage_dev = []
    for _i in range(len(stages_now)):
        if _i == st:
            continue
        _ps = set(stages_now[_i][1])
        _feats = [f for f, ps in _feat_params.items() if _ps & set(ps)]
        _dev = [(abs(float(fv_map[f]) - float(fb_map[f])) / max(abs(float(fb_map[f])), 1e-30), f)
                for f in _feats
                if isinstance(fv_map.get(f), (int, float))
                and isinstance(fb_map.get(f), (int, float)) and abs(float(fb_map[f])) > 1e-30]
        _dev.sort(reverse=True)
        _stage_dev.append({"stage": _i, "name": stage_names[_i],
                           "visited": _visited_all.count(_i),
                           "feature": _dev[0][1] if _dev else None,
                           "dev": round(_dev[0][0], 3) if _dev else None})
    _stage_dev.sort(key=lambda x: -(x["dev"] or 0))
    # 未访问阶段的“关联度”：特征偏离 + 与最差页 hint_params 的交集。
    # 泛化选择，不写死任何 stage 编号。
    _worst_hints = set()
    for _it in (state.get("page_diagnostics") or {}).get("worst") or []:
        _worst_hints |= set(_it.get("hint_params") or [])
    for _o in _stage_dev:
        _ps = set(stages_now[_o["stage"]][1])
        _o["hint_overlap"] = len(_ps & _worst_hints)
        _o["score"] = round((_o["dev"] or 0) + 0.2 * _o["hint_overlap"], 3)
    # 旧过滤（score>0）会把「没有特征映射、也不在最差页 hint 里」的未访问
    # 阶段（典型：ua/ns0accs/ns0accd）完全隐藏，LLM 以为没有可去的组。
    # 现在列出所有未访问阶段，score=0 的也保留并标注，让 LLM 自己判断。
    _unvisited_cand = [o for o in _stage_dev if o.get("visited", 0) == 0]
    _unvisited_cand.sort(key=lambda x: -(x.get("score") or 0))
    stagnation = (
        f"当前组J全零={_st_dead}  连续flat轮数={_st_flat}  指纹重复={_st_fp}\n"
        f"各阶段（visited=已访问次数；dev=该阶段映射特征的最大相对偏离）："
        f"{json.dumps(_stage_dev, ensure_ascii=False)}\n"
        f"未访问候选（visited=0，score=dev+0.2×最差页 hint 交集，降序；"
        f"score=0 表示没有特征映射/页提示，但仍可访问）："
        f"{json.dumps(_unvisited_cand[:8], ensure_ascii=False)}")
    if _st_dead or _st_fp or _st_flat >= 2:
        print(f"[decide] 🧭 停滞证据：J全零={_st_dead} flat={_st_flat} "
              f"指纹重复={_st_fp}")
        for _o in _stage_dev[:4]:
            print(f"         · stage {_o['stage']} {_o['name']} "
                  f"visited={_o['visited']} {_o['feature']} dev={_o['dev']}")

    action, reason, target, evidence, diagnosis = "continue", "规则回退", None, "", ""
    # LLM 的**原始**请求（代码改写前保存），用于生成下一轮的执行回执
    _req_action, _req_target = None, None
    switch_change = {}
    mech, mech_comp = {}, {}
    reinit_params, reinit_rationale = {}, ""
    # plan 的「定义」而不是「结论」：特征怎么算、参数合理区间、目标权重。
    # 缺了它们，decide 只能按特征名猜语义（depth 实际是比值）、按感觉给大跳值。
    _plan_now = state.get("plan") or {}
    _fdefs = [{"name": f.get("name"),
               "where": str(f.get("where") or "")[:70],
               "note": str(f.get("note") or "")[:110]}
              for f in (_plan_now.get("features") or []) if isinstance(f, dict)]
    _pb_lines = [f"{it['param']}: nominal {it.get('nominal')} "
                 f"[{it.get('lo')}, {it.get('hi')}]"
                 for it in (_plan_now.get("param_bounds") or [])
                 if isinstance(it, dict) and it.get("param")]
    _obj_full = {"err_weight": (_plan_now.get("objective") or {}).get("err_weight"),
                 "terms": obj_terms}

    # 当前层级（2026-11-05 r5）：L2 = 本域 stage 已走完（域 gate 会接管）；
    # L3 = refine（st 超出阶段表）；否则 L1。写进 prompt 供 LLM 裁剪动作集。
    _layer = "L1"
    if st >= len(stages_now):
        _layer = "L3"
    else:
        _gp = _domain_gate(state, stages_now)
        if _gp and _gp.get("stage") is not None:
            _layer = "L2"

    # r144：LLM 异常回退路径也会走到下面的 _cs_params 分支；
    # 必须在 try 外初始化，否则 TimeoutError/APIError 后 UnboundLocalError。
    _cs_params = []
    try:
        _igfb = _detect_ig_foldback(state.get("data_curves") or {})
        msgs = DECIDE_PROMPT.format_messages(
            stage=st,
            layer=_layer,
            stage_name=stage_names[st] if st < len(stage_names) else "unknown",
            stage_table=stage_table,
            feature_defs=(json.dumps(_fdefs, ensure_ascii=False) if _fdefs
                          else "（plan 未给特征定义）"),
            param_bounds=("\n".join(_pb_lines) if _pb_lines
                          else "（plan 未给参数区间）"),
            recent_decisions=(json.dumps(recent_decisions, ensure_ascii=False)
                              if recent_decisions else "（无，这是第一轮）"),
            pending_decision=(json.dumps(pending_decision, ensure_ascii=False)
                              if pending_decision else "（无）"),
            execution_receipt=(json.dumps(state.get("last_execution"), ensure_ascii=False)
                               if state.get("last_execution")
                               else "（上一轮请求与执行一致，或被代码正常接受）"),
            domain_diagnostics=(
                json.dumps(state.get("domain_diagnostics") or {}, ensure_ascii=False)
                if state.get("domain_diagnostics") else "（无域级诊断）"),
            domain_errors=(json.dumps(domain_cur, ensure_ascii=False)
                           if domain_cur else "（无）"),
            domain_feedback=(json.dumps(domain_feedback, ensure_ascii=False)
                             if domain_feedback else "（无跨域恶化）"),
            s_root_cause=_s_root_cause_hint(state),
            guardrails=(json.dumps(guardrails_eval, ensure_ascii=False)
                        if guardrails_eval else "（plan 未定义护栏）"),
            feature_map=json.dumps((state.get("plan") or {}).get("feature_to_param") or [],
                                   ensure_ascii=False),
            metric_reading=json.dumps((state.get("plan") or {}).get("metric_reading") or [],
                                      ensure_ascii=False),
            loss=state.get("fit_loss"),
            feature_dev=(json.dumps(feature_dev, ensure_ascii=False)
                         if feature_dev else "（无）"),
            mechanism_hints=mechanism_hints,
            coupling_scan=(json.dumps(scan_brief, ensure_ascii=False)
                           if scan_brief else "（尚未体检）"),
            err=err,
            best_err=state.get("best_err"),
            best_by_domain=json.dumps(
                {d: {"err": (b or {}).get("err"), "loss": (b or {}).get("loss")}
                 for d, b in (state.get("best_by_domain") or {}).items()},
                ensure_ascii=False),
            best_global_err=state.get("best_global_err"),
            per_page=json.dumps(state.get("per_page", {})),
            page_diagnostics=(
                json.dumps(state.get("page_diagnostics") or {}, ensure_ascii=False)
                if state.get("page_diagnostics") else "（无页级诊断）"),
            shape=json.dumps(shape),
            curve_coverage=json.dumps(state.get("curve_coverage") or {}
                                      , ensure_ascii=False),
            ig_foldback=(json.dumps(_igfb, ensure_ascii=False) if _igfb
                         else "（无栅流折返：正栅压段 Id 单调）"),
            ig_metrics=json.dumps(state.get("ig_metrics") or {},
                                  ensure_ascii=False),
            history=hist[-20:],
            failed_attempts=json.dumps(_failed_brief, ensure_ascii=False),
            probe_rejected=(json.dumps(state.get("probe_rejected") or {},
                                       ensure_ascii=False)
                            if state.get("probe_rejected") else "（无）"),
            param_trail=json.dumps(state.get("param_trail") or {}, ensure_ascii=False),
            per_page_history=json.dumps((state.get("per_page_history") or [])[-12:], ensure_ascii=False),
            plan_signature=json.dumps((state.get("plan") or {}).get("signature") or [],
                                      ensure_ascii=False),
            switches=json.dumps({k: v for k, v in (state.get("switches") or {}).items()
                                 if v is not None}, ensure_ascii=False),
            converged_pct=f"{conv:g}",
            budget_status=(
                "预算与剩余资源（**这是硬上限，不是建议**）：\n"
                f"- rollback {state.get('rollback_count', 0)}/{BUDGET['rollback']}；"
                f"reinit {state.get('reinit_count', 0)}/{BUDGET['reinit']}；"
                f"switch {sw_used}/{BUDGET['switch']}"
                f"（每次 mechanism 实验消耗 1 次开张，外加最多 {_EXPLORE_MAX} 轮"
                f"探索，这 {_EXPLORE_MAX} 轮会计入总轮数）；"
                f"qa {state.get('qa_retry', 0)}/{BUDGET['qa']}\n"
                f"- 总轮数 {loops}/{loop_limit}\n"
                f"- 域提前结束阈值 domain_exit_pct="
                f"{float(cfg('search', 'domain_exit_pct', default=0.15)):g}"
                "（本域误差 ≤ 该值即可切下一域）\n"
                "**请把预算当稀缺资源**：只在有明确物理依据、且局部搜索确实"
                "走不通时才动用 mechanism / reinit / rollback；不要用它替代"
                "「先想清楚再动手」。预算用尽后，代码会拒绝新的实验性动作，"
                "而不会再来问你是否值得。"),
            params=json.dumps({k: v for k, v in params_now.items() if v is not None},
                              ensure_ascii=False),
            fixed_params=json.dumps(ctx.get("fixed_params") or {}, ensure_ascii=False),
            fixed_switches=json.dumps(ctx.get("forced_switches") or {},
                                      ensure_ascii=False),
            selected=json.dumps(state.get("selected_params") or [], ensure_ascii=False),
            last_action=json.dumps(state.get("last_action") or {}, ensure_ascii=False),
            jac_summary=json.dumps(jac_summary, ensure_ascii=False),
            init_health=init_health,
            stagnation=stagnation,
            curve_compare=curve_compare,
            objective=(json.dumps(_obj_full, ensure_ascii=False) if obj_terms
                       else "（plan 未指定 objective.terms，搜索按纯误差）"),
            metric_hint=DECIDE_METRIC_HINT,
        )
        # r144：decide 始终开启 thinking（不依赖 VERBOSE）；VERBOSE 只控制是否打印。
        _verbose = os.environ.get("AGENTIC_GAN_VERBOSE", "1") not in ("0", "false", "False")
        _lsum = (state.get("log_metrics") or {}).get("summary") or {}
        if _lsum.get("n_sub") or _lsum.get("n_ig"):
            from langchain_core.messages import HumanMessage
            _rng = _lsum.get("sub_range") or [-3.5, -2.5]
            msgs = list(msgs) + [HumanMessage(content=(
                "[对数口径 · 附加诊断，不参与官方线性评分] "
                f"亚阈有效段 {_rng[0]}..{_rng[1]} V log-RMS={_lsum.get('sub_valid_rms')}%；"
                f"底噪段 (<{_rng[0]} V) log-RMS={_lsum.get('sub_floor_rms')}%（仅报告，不要拟合底噪）；"
                f"IG（排除过零点）log-RMS={_lsum.get('ig_rms')}%。"
                "线性已达标但对数仍差时：亚阈优先 nfactor/cdscd/eta0/vdscale；"
                "IG 优先 igsdio/njgs。"))]
        # 对数只保留 IG 逐曲线；Id 的亚阈段已由上面的 log_metrics 覆盖，
        # 全曲线整体对数不属于本任务口径。
        _lpp = {k: v for k, v in (state.get("log_per_page") or {}).items()
                if str(k).lower().startswith("ig")}
        if _lpp:
            from langchain_core.messages import HumanMessage
            _items = sorted(((str(k), float(v)) for k, v in _lpp.items()
                             if isinstance(v, (int, float))),
                            key=lambda kv: -kv[1])
            msgs = list(msgs) + [HumanMessage(content=(
                "[IG 逐曲线对数指标 · 附加诊断，不参与官方线性评分] "
                "log-RMS%（按 Ig-Vg 曲线，已排除底噪与过零点）："
                + "，".join(f"{k}={v:.4f}" for k, v in _items)
                + "。用法：定位最差的 Ig 偏置，对应 igsdio/njgs（低 Vgd）或 "
                "igddio/njgd（高 Vgd）。"))]
        _dpp = state.get("deriv_per_page") or {}
        if _dpp:
            from langchain_core.messages import HumanMessage
            _ditems = sorted(((str(k), float(v)) for k, v in _dpp.items()
                              if isinstance(v, (int, float))),
                             key=lambda kv: -kv[1])
            msgs = list(msgs) + [HumanMessage(content=(
                "[gm/gds 导数指标 · 附加诊断，不参与官方线性评分] "
                "相对误差（按曲线，归一化到数据导数最大值；亚阈 gm 与高场 gds 最敏感）："
                + "，".join(f"{k}={v:.4f}" for k, v in _ditems)
                + "。用法：gm 偏差看亚阈/阈值区形状（nfactor/cdscd/voff），"
                "gds 偏差看高 Vds 输出电导（lambda/rsc/rdc）；"
                "线性 per_page 仍是主判据。"))]
        if cfg("llm", "decide_tools", default=True):
            resp = await _ask_with_tools(msgs, [get_equations],
                                         thinking=True, tag="decide",
                                         verbose=_verbose)
        else:
            resp = await _ask(msgs, thinking=True, tag="decide")
        if _verbose and id(resp) not in getattr(_core_mod, "_STREAMED_IDS", set()):
            th = _thinking_of(resp.content)
            if th:
                print("         " + _prefix_lines(th if _LOG_CHARS <= 0 else th[:_LOG_CHARS], "[思考] "))
            print("         " + _prefix_lines(_text_of(resp.content) if _LOG_CHARS <= 0 else _text_of(resp.content)[:_LOG_CHARS], "[正文] "))
        d = extract_json(_text_of(resp.content))
        action = d.get("action", "continue")
        target = d.get("target_stage")
        _req_action, _req_target = action, target   # 代码改写前的原始请求
        # r35：跨域护栏硬规则——S/Pulse 阶段若上一轮 check 判定 IV/CV 相对基线
        # 回归超限，本轮不执行任何新动作（尤其 mechanism/custom_stage），
        # 强制回滚到历史最优，避免为了 S 继续牺牲 IV/CV。
        _creg = state.get("cross_domain_regression") or {}
        if _creg and action not in ("finish", "qa", "rollback"):
            _creg_txt = "，".join(
                f"{_d} {_x['before']:.3f}→{_x['after']:.3f}"
                for _d, _x in _creg.items())
            print(f"[decide] ⛔ 跨域护栏触发（{_creg_txt}）→ "
                  f"忽略 {action}，强制 rollback")
            action = "rollback"
            target = None
            reason = f"跨域护栏：{_creg_txt}，回滚到历史最优后再调"
            # 防止本轮仍按 LLM 请求应用机制参数/改开关
            d.pop("mechanism", None)
            d.pop("custom_stage", None)
            d.pop("switch_change", None)
        reason = d.get("reason", "") if not _creg else reason
        evidence = d.get("evidence", "")
        diagnosis = d.get("diagnosis", "")
        switch_change = d.get("switch_change") or {}
        # 临时自定义阶段（2026-11-05）：LLM 可把跨 stage 的共线参数组合成
        # 一个临时阶段联合搜索（典型：u0+rsc/rdc）。依据来自 get_equations
        # 返回的 couples（asmhemt.va 的 Ids/Vdsat/Rsource 方程）。
        _cs = d.get("custom_stage") if isinstance(d.get("custom_stage"), dict) else {}
        _pinned = set(((ctx or {}).get("fixed_params") or {}).keys())
        _cs_params = [str(p) for p in (_cs.get("params") or [])
                      if str(p) in kb_params() and bounds_for(str(p))
                      and str(p) not in _pinned]
        _cs_reason = str(_cs.get("reason") or "")[:120]
        if len(_cs_params) < 2:
            _cs_params = []
        elif _cs_params:
            print(f"[decide] 🧩 申请自定义阶段：{_cs_params}（{_cs_reason[:60]}）")
        # reinit：LLM 判断初值不可用时，给出新的初值候选（最多 3 次）
        reinit_params, reinit_rationale = {}, ""
        if action == "reinit":
            _raw_ip = d.get("init_params") or {}
            if isinstance(_raw_ip, dict):
                for _p, _v in _raw_ip.items():
                    if str(_p) in _pinned:
                        print(f"         🔒 reinit 忽略固定参数 {_p}={_v!r}")
                    elif str(_p) in kb_params() and isinstance(_v, (int, float)):
                        reinit_params[str(_p)] = _clip_domain(float(_v), str(_p))
                    else:
                        print(f"         ⚠️ reinit 忽略未知参数 {_p}={_v!r}")
            reinit_rationale = str(d.get("init_rationale") or "")[:200]
            if not reinit_params:
                print("[decide] ⛔ reinit 没有有效 init_params → 降级 continue")
                action = "continue"
            elif int(state.get("reinit_count", 0)) >= BUDGET["reinit"]:
                print(f"[decide] ⛔ reinit 已用 {state.get('reinit_count')}/{BUDGET['reinit']} 次 → 降级 continue")
                action = "continue"
            else:
                print(f"[decide] ♻️ reinit（第 {int(state.get('reinit_count', 0)) + 1}/{BUDGET['reinit']} 次）："
                      f"{reinit_params} ｜ {reinit_rationale[:60]}")
        # 机制假设：LLM 可越过映射表，给出「开关 + 配套参数初值」的完整验证方案
        mech = d.get("mechanism") if isinstance(d.get("mechanism"), dict) else {}
        _msw = mech.get("switch_change") or {}
        if isinstance(_msw, dict) and _msw:
            switch_change = {**(switch_change if isinstance(switch_change, dict) else {}),
                             **_msw}
        _raw_comp = mech.get("companion_params") or {}
        if isinstance(_raw_comp, dict):
            _kb = kb_params()
            for _p, _v in _raw_comp.items():
                if str(_p) in _pinned:
                    print(f"         🔒 忽略固定参数的配套值 {_p}={_v!r}")
                elif str(_p) in _kb and isinstance(_v, (int, float)):
                    mech_comp[str(_p)] = float(_v)
                else:
                    print(f"         ⚠️ 忽略未知配套参数 {_p}={_v!r}")
        if mech.get("hypothesis"):
            print(f"[decide] 💡 机制假设：{str(mech['hypothesis'])[:90]}")
        if mech_comp:
            print(f"[decide] 🧪 配套参数初值：{mech_comp}")
        print(f"[decide] LLM → {action} {target or ''}（{reason[:60]}）")
    except Exception as e:
        print(f"[decide] ⚠️ LLM 失败（{type(e).__name__}），回退规则")
        nums = hist
        if len(nums) >= 2 and (nums[-2] - nums[-1]) / max(nums[-2], 1e-9) < 0.05:
            action = "finish"
            reason = "停滞（规则回退）"
        elif st >= len(stages_now) - 1:
            action = "finish"
            reason = "阶段走完（规则回退）"

    # ── 停滞证据已在 LLM 调用前提供（J全零/flat/指纹重复/未访问阶段）。
    #    这里不再强制换组：由 LLM 根据证据选择 switch_group / continue。
    #    防死循环由 loop_limit 与图预算（recursion_limit）兜底。
    #    （2026-11-01 重构：删除「零响应换组」和「指纹重复换组」两条强制规则）

    # ── 覆盖率兜底（r26，泛化）：连续 flat 且存在“有特征/最差页关联”的未访问
    #    stage 时，若当前动作仍是回到已访问组/下一组，切到 score 最高的未访问组。
    #    不写死 stage 编号，score 由运行时特征偏离与最差页 hint 计算。
    if _st_flat >= 2 and _unvisited_cand and action in ("continue", "switch_group"):
        # 域锁生效时，兜底不能选跨域 stage——否则每轮都被域锁拒绝、白耗一轮
        # （实测：flat=5 兜底选 S，连续被拒，而本域还有未访问组）。
        _lock_on = bool(cfg("search", "nested_domain_gate", default=False))
        _cur_dom_b = None
        if 0 <= st < len(stages_now):
            _cur_dom_b = _domain_of_stage(
                stages_now[st][0],
                stages_now[st][1] if len(stages_now[st]) > 1 else None)
        _cands_b = list(_unvisited_cand)
        if _lock_on and _cur_dom_b:
            _same = [o for o in _unvisited_cand
                     if _domain_of_stage(
                         stages_now[o["stage"]][0],
                         stages_now[o["stage"]][1]
                         if len(stages_now[o["stage"]]) > 1 else None) == _cur_dom_b]
            _cands_b = _same
        if not _cands_b:
            print(f"[decide] （覆盖率兜底跳过：本域 {_cur_dom_b or '?'} 无未访问 stage）")
        else:
            _c = _cands_b[0]
            _cur_tgt = st + 1 if action == "continue" else None
            if isinstance(target, str) and target.strip().isdigit():
                _cur_tgt = int(target.strip())
            if _cur_tgt != _c["stage"]:
                print(f"[decide] 🧩 覆盖率兜底：flat={_st_flat}，切到未访问 "
                      f"stage {_c['stage']}（{_c['name']}，score={_c['score']}）")
                action, target = "switch_group", str(_c["stage"])
                reason = (f"覆盖率兜底：连续 flat，未访问阶段 {_c['name']} "
                          f"与 {_c.get('feature')}（dev={_c.get('dev')}）相关")
    # ── 目标阶段解析（仅校验，不做回访上限拦截）──────────
    visited = list(state.get("visited_stages", []))
    visited.append(st)
    stage_names_all = stage_names
    # 目标阶段解析结果必须在后面路由链里复用（以前只在打印里用，导致
    # mech_applied 分支拿不到 target —— iv_step9 三次「想跳阶段被拽回」）。
    target_idx = None
    if action in ("rollback", "switch_group"):
        tidx = None
        if target:
            tt = str(target).strip()
            if tt.isdigit() and 0 <= int(tt) < len(stage_names_all):
                tidx = int(tt)
            elif tt in stage_names_all:
                tidx = stage_names_all.index(tt)
        if tidx is None and action == "rollback":
            tidx = max(0, st - 1)
        if action == "switch_group" and tidx is None:
            print(f"[decide] ⚠️ 无效 target={target!r} → 降级为 continue")
            action, target = "continue", None
        # 2026-11-01 重构：删除回访上限。LLM 有证据要回访时不再被改成 finish；
        # 防循环由 loop_limit + 图预算兜底。这里只打印回访次数。
        target_idx = tidx
        if tidx is not None:
            print(f"[decide] ↩️ 目标阶段 {stage_names_all[tidx]}({tidx})"
                  f"（历史第 {visited.count(tidx)} 次访问）")

    # ── r51：域锁 ──────────────────────────────────────────────
    # 初模阶段（当前域未完成）禁止跨域跳转；S/Pulse 阶段允许回访 IV/CV
    # （S 的偏差常来自 IV/CV 未收敛）；所有域完成后允许回访旧域。
    # 跨域回访统一计入 domain_rollback 预算，防死循环。
    _domain_rb_new = dict(state.get("domain_rollback") or {})
    _lock_note = ""
    if (cfg("search", "nested_domain_gate", default=False)
            and action == "switch_group" and target_idx is not None
            and 0 <= st < len(stages_now)):
        _cur_dom_l = _domain_of_stage(
            stages_now[st][0],
            stages_now[st][1] if len(stages_now[st]) > 1 else None)
        _tgt_s = stages_now[target_idx]
        _tgt_dom_l = _domain_of_stage(
            _tgt_s[0], _tgt_s[1] if len(_tgt_s) > 1 else None)
        if _tgt_dom_l != _cur_dom_l:
            _doms_l = {_domain_of_stage(s[0], s[1] if len(s) > 1 else None)
                       for s in stages_now}
            _all_done_l = all(_domain_complete(state, stages_now, d)
                              for d in _doms_l)
            # S/Pulse 只允许「回访 IV/CV」，不允许正向跳到其他域：
            # 否则 S 未达标（最差页 3.09）时会直接跳到 pulse，最差页没人调。
            _sp_l = (_cur_dom_l in ("s", "pulse")
                     and _tgt_dom_l in ("iv", "cv"))
            _budget_l = int(cfg("search", "domain_rollback_budget", default=2))
            _used_l = int(_domain_rb_new.get(_tgt_dom_l, 0))
            if not (_sp_l or _all_done_l
                    or _domain_complete(state, stages_now, _cur_dom_l)):
                action, target, target_idx = "continue", None, None
                _lock_note = (f"域锁：本域 {_cur_dom_l} 未完成，"
                              f"禁止跳到 {_tgt_dom_l}")
                print(f"[decide] 🔒 {_lock_note}")
            elif _used_l >= _budget_l:
                action, target, target_idx = "continue", None, None
                _lock_note = (f"回访预算用尽：{_tgt_dom_l} "
                              f"{_used_l}/{_budget_l}")
                print(f"[decide] 🔒 {_lock_note}")
            else:
                _domain_rb_new[_tgt_dom_l] = _used_l + 1
                print(f"[decide] ↩️ 跨域回访 {_cur_dom_l}→{_tgt_dom_l}"
                      f"（预算 {_domain_rb_new[_tgt_dom_l]}/{_budget_l}）")
    if _lock_note:
        reason = ((reason or "") + f"（{_lock_note}）")[:500]

    # ── 大回环：域级 gate（2026-11-05 分支，search.nested_domain_gate）──
    # 本域全部 stage 已访问 → 由域级动作接管，避免小回环的 switch_group
    # 跳过未执行的组（内部实验 实测：stage 0 直接跳 6，绕过合并组 2）。
    # 关闭时完全不改变现有行为。
    _gate = _gp if "_gp" in dir() else _domain_gate(state, effective_stages(state))
    if _gate and _gate.get("stage") is not None:
        action, target = "switch_group", _gate["stage"]
        target_idx = int(_gate["stage"])
        if _gate.get("rollback"):
            _domain_rb_new = dict(_gate["rollback"])
        print(f"[decide] 🔁 域级 gate：{_gate['why']}")
    elif _gate and _gate.get("stage") is None:
        action, target, target_idx = "finish", None, None
        print(f"[decide] 🔁 域级 gate：{_gate['why']} → finish")

    # ── 代码强制约束（不完全信任 LLM）──────────────────────
    # 形状判据完全由 plan 定义的护栏决定 —— 这里不再出现任何写死的指标名。
    # 回滚目标与参数名无关：只认「最近一次所有 hard 护栏都通过」的安全点
    snap = state.get("safe_snapshot")

    hard_bad = [g for g in guardrails_eval
                if g.get("severity") == "hard" and g.get("status") == "violated"]
    # 跨域护栏误伤（r9）：CV 阶段只调电容参数，却会被 IV 特征护栏
    # （selfheat_drop 等）反复否决/回滚（内部实验 实测）。按当前阶段域过滤：
    # 非同域护栏只记录，不参与否决/回滚。域归属用特征名前缀判断。
    if _cur_dom and hard_bad:
        def _guard_dom(_g):
            _n = str(_g.get("name") or "").lower()
            if _n.startswith(("cgd_", "cgs_", "cgg_", "c_plateau", "cgc")):
                return "cv"
            return "iv"
        _off = [g for g in hard_bad if _guard_dom(g) != _cur_dom]
        if _off:
            print("[decide] 护栏按域过滤：忽略非同域护栏 "
                  f"{[g.get('name') for g in _off]}（当前域 {_cur_dom}）")
            hard_bad = [g for g in hard_bad if _guard_dom(g) == _cur_dom]
    hard_bad.sort(key=lambda g: -float(g.get("weight", 1.0)))   # 高权重在前
    rollback_to_check = False
    if hard_bad:
        names = ", ".join(f"{g.get('name')}(w={g.get('weight', 1.0):g})"
                          for g in hard_bad)
        if action == "finish":
            print(f"[decide] ⛔ 护栏否决：{names} → 继续调参")
            action, reason = "continue", f"护栏未通过：{names}（代码）"
        # 只有最高权重 ≥1 的护栏才值得回滚；低权重只抑制 finish
        top_w = float(hard_bad[0].get("weight", 1.0))
        if snap and state.get("rollback_count", 0) < BUDGET["rollback"] and top_w >= 1.0:
            mcp = runtime.context["mcp"]
            for k, v in snap.items():
                if v is not None:
                    await mcp.setp(runtime.context, k, v)
            print(f"[decide] ⚠️ 护栏违反({names}) → 回滚到最近安全点，重新测量")
            rollback_to_check = True
    elif not guardrails_eval:
        print("[decide] ⚠️ plan 未定义可求值护栏 → 本轮没有形状兜底判据")

    # 轮数上限已在 decide 入口检查（见函数开头），这里不再重复——
    # 否则早返回分支会绕过它（2026-11-02 修复）。

    # 映射到图节点
    n_stages = len(stages_now)

    # ⭐ 全局机制实验预算（2026-11-02 修）：switch_count 跨切组/回滚累计，
    # 用尽后拒绝「新开」的开关调整与机制假设；当前试验的探索轮不受此限，
    # 由 trial.rounds vs _EXPLORE_MAX 单独收口。
    _mech_budget_rejected = False
    if (switch_change or mech_comp) and sw_used >= BUDGET["switch"]:
        print(f"[decide] ⛔ switch 预算用尽（{sw_used}/{BUDGET['switch']}）→ 拒绝新机制实验"
              f"（开关 {sorted(switch_change) or '无'}，"
              f"配套参数 {sorted(mech_comp) or '无'}）")
        _mech_budget_rejected = True
        switch_change, mech_comp = {}, {}

    # ⭐ 开关调整优先：物理假设错了，参数怎么调都是补偿一个错误的结构。
    # 应用后必须重新测量（当前 J / 误差 / 曲线都基于旧开关）。
    sw_now = dict(state.get("switches") or {})
    switch_applied = False
    # r54：显式开关配置不允许被 decide 改回去
    if switch_change and ctx.get("forced_switches"):
        switch_change, _sw_drop = _drop_forced_switches(
            switch_change, ctx.get("forced_switches"))
        if _sw_drop:
            print(f"[decide] 🔒 显式开关不可改，忽略 switch_change {_sw_drop}")
    if switch_change:
        res = await apply_switches(mcp, ctx, switch_change)
        if res["applied"]:
            sw_now.update(res["applied"])
            switch_applied = True
            print(f"[decide] ⚙️ 调整效应开关 → {res['applied']}，重新测量")
            action, reason = "switch", f"调整开关 {res['applied']}"
        if res["rejected"]:
            print(f"[decide] ⚠️ 无法识别的开关（已忽略）：{res['rejected']}")

    # ⭐ 配套参数初值：机制假设的关键。开关只是通路，初值不对就永远进不了工作区
    # （实测：fp1mod 默认 vofffp1=-25V，扫描栅压 [-5,2] 全在场板开启区之外，
    #   Cgs 被撑到 17pF）。初值由 LLM 按内禀知识给，代码只负责校验与应用。
    mech_before = {}
    mech_applied = False
    _probe_rejected = {}      # 探测失败被拒的假设（r14：反馈给下一轮 decide）
    if mech_comp:
        # 完整快照必须逐个 getp：state.params 可能与模型失配，而且可能
        # 缺参数（探索轮改过但 subset 没选中的，如 ns0accs/ns0accd）。
        # 实测 iv_step12：回滚 17 个参数后误差 0.3354 ≠ 试验起点 0.2539，
        # 就是因为快照没覆盖 stage 2 的 access 参数。
        _plan_k = state.get("plan") or {}
        _stage_keys = set()
        for _stg in (_plan_k.get("stage_order") or []):
            if isinstance(_stg, list):
                _stage_keys.update(_stg)
            elif isinstance(_stg, dict):
                _stage_keys.update(_stg.get("params") or [])
        _snap_keys = (set((state.get("params") or {}).keys())
                      | _stage_keys | set(mech_comp))
        for _k in sorted(_snap_keys):
            try:
                _cur = await mcp.getp(ctx, _k)
            except Exception:
                _cur = None
            _fallback = (state.get("params") or {}).get(_k)
            if _cur is not None:
                mech_before[_k] = float(_cur)
            elif _fallback is not None:
                mech_before[_k] = float(_fallback)
        for _p, _v in mech_comp.items():
            try:
                _old = await mcp.getp(ctx, _p)
            except Exception:
                _old = None
            if _old is not None:
                mech_before[_p] = float(_old)
        # 探测后再应用（2026-11-05）：单点应用可能刚好落在坏区
        # （内部实验：cgdl=1e-13 把误差 0.25→0.78）。先做 4 方向 × 2 尺度
        # 探测（与 scan 同构），选最优候选；探测失败才用 LLM 给的初值。
        _probe = None
        try:
            _moves = {}
            for _p, _v in mech_comp.items():
                _cur = mech_before.get(_p)
                if _cur is None:
                    continue
                _moves[_p] = (abs(float(_v) - float(_cur))
                              or abs(float(_cur)) * 0.1)
            if _moves:
                _probe_dom = _probe_domains(state, _cur_dom, st)
                print(f"[probe] 范围="
                      f"{'global（联调）' if _probe_dom is None else '/'.join(sorted(_probe_dom)) + '（域内）'}")
                # 把 LLM 完整初值一起交给探测（作为额外候选点）
                _targets = {}
                for _p, _v in mech_comp.items():
                    if _p in _moves:
                        try:
                            _targets[_p] = float(_v)
                        except (TypeError, ValueError):
                            pass
                _probe = await probe_candidates(
                    mcp, ctx, {k: mech_before[k] for k in _moves}, _moves,
                    targets=_targets or None,
                    domains=_probe_dom,
                    profile=state.get("dataset_profile"), plan=state.get("plan"))
        except Exception as _e:
            print(f"[decide] (配套参数探测跳过：{type(_e).__name__}: {_e})")
        if _probe and _probe.get("gain", 0) > 0:
            for _p, _v in _probe["params"].items():
                await mcp.setp(ctx, _p, _v)
            # r20：电容参数在 1e-13 量级，round(v,4) 会把它们全显示成 0.0，
            # 看起来像「探测把参数打零」（内部实验 复盘时误读）。用科学计数法。
            print(f"[decide] 🎯 配套参数经探测修正（{_probe['gain']:+.1%}）："
                  f"{ {k: f'{float(v):.3g}' for k, v in _probe['params'].items()} }")
            mech_applied = True
            print(f"[decide] 🧪 配套参数已应用，进入实验性探索（最多 5 轮）")
        elif _probe:
            # 探测基线就是当前参数；探测无改善（甚至 -196%）说明 LLM 初值方向整体是坏的
            # （内部实验 实测：{cgdl:1.5e-13, vdsatcv:35} 把 CV err 从 0.43 打到 22）。
            # 此时必须**保持当前参数**，不能退回 LLM 初值——那不是保守，是把模型扔进坏区。
            # 同时把「这条假设被证伪」反馈给下一轮 decide，让它换路径而不是重复同一假设（r14）。
            _probe_rejected = {
                "hypothesis": str(mech.get("hypothesis") or "")[:150],
                "companion_params": {k: round(float(v), 6)
                                     for k, v in mech_comp.items()},
                "probe_gain": round(float(_probe.get("gain", 0)), 4),
                "probe_best": _probe.get("params"),
                "stage": st,
            }
            print(f"[decide] ⛔ 配套参数探测无改善（{_probe.get('gain', 0):+.1%}）"
                  f" → 不应用，保持当前参数（假设已反馈，下一轮换路径）")
        else:
            # 探测没跑起来（无候选/异常）：退回 LLM 初值，但明确标注未经探测
            for _p, _v in mech_comp.items():
                await mcp.setp(ctx, _p, _v)
            print("[decide] ⚠️ 探测未执行 → 用 LLM 初值（未经探测验证）")
            mech_applied = True
            print(f"[decide] 🧪 配套参数已应用，进入实验性探索（最多 5 轮）")

    # 本轮若改过模型参数（如回滚恢复 best），把这些值同步回 state.params，
    # 避免下一轮的起点/快照建立在旧值上（iv_step12 的失配链）。
    _params_sync = {}
    _plan_upd = None      # 自定义阶段/阶段表修正会改写 plan.stage_order
    _revise_vis = None    # 阶段表修正后的 visited_stages（按签名迁移）
    _cache_inval = []     # 本轮要失效的缓存原因（reinit/开关/回滚）
    # ⭐ 收敛判据：误差已低于收敛线 → 不再继续搜索，直接进 QA。
    # 放在最前面，因为此时再调参只会浪费时间（分数提升微乎其微）。
    # 2026-11-05：check 改为域内校验后，err 是本域误差——必须所有阶段都访问过
    # 才允许 QA，否则 IV 达标就会在 CV 还没提的情况下提前结束。
    _all_visited = (set(int(x) for x in (state.get("visited_stages") or []))
                    >= set(range(len(effective_stages(state)))))
    # 域级 gate 已判定切下一域时，本域收敛线不得抢跑 QA：_all_visited 只看
    # 当前域阶段表，否则 IV 达标会在 CV 未提时提前收尾（实测 9.1% vs 77%）。
    _gate_next = bool(_gate and _gate.get("stage") is not None)
    _err_global = None
    if err is not None and err <= conv and _all_visited and not _gate_next:
        # L3 · 全局 check：QA 是全局判定，必须用全域误差确认（r5）。
        # check 在 A/B 阶段只测本域，err 是本域误差，不能直接拿来进 QA。
        _g_per = {}
        try:
            _g_agg, _g_per = await mcp.view_pages(ctx, state.get("dataset_profile"))
            # IV 负电流段不参与：用 check 导出的当前模型曲线重算 IV 页误差
            _gp2, _ga2 = iv_pages_ignoring_neg(state.get("model_curves"),
                                               _g_per, ctx)
            if _ga2 is not None:
                _g_per, _g_agg = _gp2, _ga2
            _err_global = _g_agg
        except Exception as _e:
            print(f"[decide] ⚠️ 全局 check 失败：{type(_e).__name__}: {_e}")
        # QA 页级门（r13）：所有页都要 ≤ page_gate_threshold，避免单页崩坏
        # （如 Cgd 0.65）被聚合误差掩盖后直接进 QA。
        _pg_thr = float(cfg("search", "page_gate_threshold", default=0.12))
        _g_max = max((v for v in (_g_per or {}).values()
                      if isinstance(v, (int, float))), default=0.0)
        _g_worst = sorted(((_p, _v) for _p, _v in (_g_per or {}).items()
                           if isinstance(_v, (int, float))),
                          key=lambda kv: -kv[1])[:3]
        if _err_global is not None and _err_global <= conv and _g_max <= _pg_thr:
            print(f"[decide] ✅ 本域 {err:.4%} ≤ {conv:.2%}，"
                  f"全局 {_err_global:.4%} ≤ {conv:.2%}，"
                  f"最差页 {_g_max:.4%} ≤ {_pg_thr:.2%} → 进入 QA")
            nxt_action, nxt_stage = "qa", st
        else:
            _why = (f"全局 {_err_global:.4%} > {conv:.2%}"
                    if (_err_global is None or _err_global > conv)
                    else f"最差页 {_g_max:.4%} > {_pg_thr:.2%}")
            print(f"[decide] ⏸ QA 页级门未过（{_why}）→ 继续 fit；"
                  f"最差页 {[(p, round(v, 3)) for p, v in _g_worst]}")
            nxt_action, nxt_stage = "fit", st
    elif action == "reinit" and reinit_params:
        # LLM 判断初值不可用：回到 init，用新初值重跑候选评估。
        # 初值整组更换 → 参数点缓存全部失效（统一走 invalidate，不再手写）。
        _cache_inval.append("reinit")
        nxt_action, nxt_stage = "reinit", st
    elif switch_applied:
        nxt_action, nxt_stage = "check", st
    elif mech_applied:
        # 只改了配套参数（没动开关）：进入联合探索。
        # 「大跳后先就地收敛」的旧逻辑只在 LLM 没指定目标时成立；
        # 若 LLM 同时给了 switch_group + target，配套参数往往属于目标阶段
        # （如阶段1的 u0/vsat/lambda），必须去那里收敛——否则会在当前阶段的
        # 错误参数族里检验假设（iv_step9 三次实测：目标阶段 1 全部被拽回 4）。
        nxt_action = "fit"
        nxt_stage = (target_idx if (action == "switch_group" and target_idx is not None)
                     else st)
    elif rollback_to_check:
        nxt_action, nxt_stage = "check", st
    elif action == "revise_stage_order":
        # 整份阶段表修正：LLM 基于数据事实/诊断提交新表。
        # 校验预算与格式，按阶段签名迁移 visited/stage，参数与历史保留。
        _new_order = _parse_revise_order(d.get("stage_order"), ctx)
        _rv_used = int(state.get("revise_stage_count", 0))
        _rv_max = int(cfg("search", "revise_stage_max", default=2))
        if _new_order is None:
            print("[decide] ⛔ 阶段表修正被拒：格式/内容无效"
                  "（至少 2 组；参数须在知识库且非固定项）")
            nxt_action, nxt_stage = "fit", st
        elif _rv_used >= _rv_max:
            print(f"[decide] ⛔ 阶段表修正预算用尽（{_rv_used}/{_rv_max}）→ 忽略")
            nxt_action, nxt_stage = "fit", st
        else:
            _old_tab = effective_stages(state)
            _new_plan = {**(state.get("plan") or {}),
                         "stage_order": _new_order}
            _new_tab = effective_stages({**state, "plan": _new_plan})
            _rv_vis, _rv_st = _remap_visited_tables(
                _old_tab, _new_tab, state.get("visited_stages"), st)
            _plan_upd = _new_plan
            _revise_vis = _rv_vis
            nxt_action, nxt_stage = "fit", _rv_st
            print(f"[decide] 🧭 阶段表修正（{_rv_used + 1}/{_rv_max}）："
                  f"{len(_new_tab)} 组，stage {st} → {_rv_st}，"
                  f"visited {state.get('visited_stages')} → {_rv_vis}")
    elif _cs_params:
        # 临时自定义阶段：追加到 stage_order 末尾并跳过去。
        # 预算 + 去重：被已有阶段覆盖的组不重复建，避免 LLM 反复建组；
        # 超过 custom_stage_max（默认 3）次即拒绝。
        _cs_used = int(state.get("custom_stage_count", 0))
        _cs_max = int(cfg("search", "custom_stage_max", default=3))
        _so = [list(g) for g in ((state.get("plan") or {}).get("stage_order") or [])
               if isinstance(g, (list, tuple))]
        _covered = any(set(_cs_params) <= set(g) for g in _so)
        _fb_stage = (target_idx if (action == "switch_group" and target_idx is not None)
                     else st)
        if _cs_used >= _cs_max:
            print(f"[decide] ⛔ 自定义阶段预算用尽（{_cs_used}/{_cs_max}）→ 忽略")
            nxt_action, nxt_stage = "fit", _fb_stage
        elif _covered:
            print(f"[decide] ⓘ 自定义阶段 {_cs_params} 已被现有阶段覆盖 → 忽略")
            nxt_action, nxt_stage = "fit", _fb_stage
        else:
            _so.append(_cs_params)
            _plan_upd = {**(state.get("plan") or {}), "stage_order": _so}
            nxt_action, nxt_stage = "fit", len(_so) - 1
            print(f"[decide] 🧩 自定义阶段 → stage {nxt_stage}：{_cs_params}")
    # 只有 continue 在最后一个阶段才等于「没得走了」。
    # switch_group 是主动回到更早的组重做，与是不是最后一段无关 —— 不能吞掉。
    elif action == "finish" or (st >= n_stages - 1 and action == "continue"):
        # r18：finish 出口也必须过 L3 全局 + 页级门。
        # 旧逻辑只在「err ≤ conv 且全 stage 访问」的收敛快捷路径做页级门；
        # 域级 gate 强制 finish（或 LLM 主动 finish）时直接进 QA——
        # 内部实验 实测：cgd_vds15=0.601、worst MAX 63.9% 仍进 QA，必失败。
        _fin_ok, _fin_why = True, ""
        try:
            _f_agg, _f_per = await mcp.view_pages(ctx, state.get("dataset_profile"))
            _fp2, _fa2 = iv_pages_ignoring_neg(state.get("model_curves"),
                                               _f_per, ctx)
            if _fa2 is not None:
                _f_per, _f_agg = _fp2, _fa2
            _f_thr = float(cfg("search", "page_gate_threshold", default=0.12))
            _f_max = max((v for v in (_f_per or {}).values()
                          if isinstance(v, (int, float))), default=0.0)
            if _f_agg is None:
                _fin_ok, _fin_why = False, "全局误差不可用"
            elif _f_agg > conv:
                _fin_ok, _fin_why = False, f"全局 {_f_agg:.4f} > 收敛线 {conv:.4f}"
            elif _f_max > _f_thr:
                _fin_ok, _fin_why = False, f"最差页 {_f_max:.4f} > 页级门 {_f_thr:.2f}"
        except Exception as _e:
            print(f"[decide] ⚠️ finish 全局校验失败：{type(_e).__name__}: {_e}")
        if _fin_ok:
            nxt_action, nxt_stage = "qa", st
        else:
            nxt_action, nxt_stage = "fit", st
            _fin_forced = f"finish 被页级门拦下（{_fin_why}）→ 继续 fit"
            print(f"[decide] ⏸ {_fin_forced}")
    elif action == "switch_group" and target:
        # target_idx 已在上面的解析块里算好（含降级判断），这里直接复用
        nxt_stage = (target_idx if target_idx is not None
                     else min(st + 1, n_stages - 1))
        nxt_action = "fit"
    elif action == "rollback":
        # 回滚前先恢复最优参数，避免从「已退化的当前点」重新出发。
        # 初模优先本域最优；跳域联调后本域没有记录才用全局最优。
        _stages_rb2 = effective_stages(state)
        _dom_rb2 = None
        if 0 <= st < len(_stages_rb2):
            _gs2 = _stages_rb2[st]
            _dom_rb2 = _domain_of_stage(
                _gs2[0], _gs2[1] if len(_gs2) > 1 else None)
        _db2 = (state.get("best_by_domain") or {}).get(_dom_rb2) or {}
        # 只用本域最优快照；全局 best_params 可能是另一域/早期点（参数与
        # best_err 不对应），不能用于域内回滚。没有本域快照就保持当前参数。
        bp = _db2.get("params")
        _err_bp = _db2.get("err", state.get("best_err"))
        _params_sync = {}
        _cur = state.get("params") or {}
        _same = bool(bp) and all(
            (k not in _cur) or abs(float(_cur.get(k, 0)) - float(v))
            <= 1e-9 * max(1.0, abs(float(v)))
            for k, v in (bp or {}).items() if isinstance(v, (int, float)))
        if bp and not _same:
            mcp = runtime.context["mcp"]
            for k, v in bp.items():
                await mcp.setp(runtime.context, k, v)
            # 模型已恢复，state.params 必须同步：否则下一轮摘要/快照
            # 仍按旧起点计算（iv_step12 的失配就是这么来的）。
            _params_sync = dict(bp)
            print(f"[decide] 回滚 → 恢复本域最优参数 {bp}（err={_err_bp}）")
        elif bp and _same:
            # r186：参数已经是本域最优，再回滚不会改变任何东西；跳过，
            # 避免 best_err 口径不一致时反复回滚。
            print("[decide] 回滚跳过：当前参数已等于本域最优（避免闭环）")
        else:
            print(f"[decide] 回滚 → 本域 {_dom_rb2} 无最优快照，保持当前参数")
        # r186：回滚只恢复参数，不退阶段；当前阶段用 best 参数重新收敛，
        # 若阶段已判无效，由下一轮 decide 的 switch_group 推进。
        nxt_action, nxt_stage = "fit", st
    else:
        nxt_action, nxt_stage = "fit", st + 1

    print(f"[decide] stage {st} → {nxt_stage}（{nxt_action}）")
    # ── 人读摘要：为什么这么走 ──
    _why = (reason or "").replace("\n", " ")[:110]
    print(f"[摘要] 决策 {action} → 下一步 {nxt_action}"
          f"{f'（stage {nxt_stage}）' if nxt_action == 'fit' else ''}｜因为：{_why}")
    # ── 执行回执：记录「LLM 请求 vs 代码实际落地」的差异，供下一轮注入 ──
    # 目的：LLM 看到的状态若与它请求的路径不一致，以前会把代码覆盖当成
    # 「自己的假设失败」，并为不存在的结果编物理因果（iv_step9 第 8 轮）。
    _overrides = []
    if _req_action and _req_action != action:
        _overrides.append(f"action 被代码从 {_req_action} 改为 {action}")
    if (_req_action == "switch_group" and target_idx is not None
            and (nxt_action, nxt_stage) != ("fit", target_idx)):
        _overrides.append(f"目标阶段 {target_idx} 未执行，实际落在 "
                          f"{nxt_action}@stage {nxt_stage}")
    if _mech_budget_rejected:
        _overrides.append(f"机制实验被拒绝：switch 预算已用尽"
                          f"（{sw_used}/{BUDGET['switch']}），本轮 mechanism 未执行")
    _exec_receipt = ({"round": state.get("loop_count", 0),
                      "requested_action": _req_action,
                      "requested_target": _req_target,
                      "actual_next_action": nxt_action,
                      "actual_next_stage": nxt_stage,
                      "overrides": _overrides} if _overrides else {})
    if _overrides:
        print(f"[decide] 📋 执行回执：{'; '.join(_overrides)}")

    res = {
        "stage": nxt_stage,
        "fingerprints": fps,
        "last_execution": _exec_receipt,
        "history": [err],
        "next_action": nxt_action,
        "visited_stages": visited,
        "switches": sw_now,
        "rollback_count": state.get("rollback_count", 0) + (1 if rollback_to_check else 0),
        "reinit_params": reinit_params if nxt_action == "reinit" else {},
        "reinit_count": int(state.get("reinit_count", 0))
                        + (1 if nxt_action == "reinit" else 0),
        # 机制实验开张次数：开关调整或配套参数初值每应用一次 +1（跨阶段累计）
        "switch_count": sw_used + (1 if (switch_applied or mech_applied) else 0),
        # 本轮决定先挂起，等下一轮 check 拿到结果后配对成完整决策记录
        "pending_decision": {
            "round": state.get("loop_count", 0),
            "stage": st,
            "observed": {"err": err, "features": state.get("feature_values") or {}},
            "action": action,
            "reason": reason[:500],
            "evidence": evidence[:200],
            "diagnosis": diagnosis[:200],
        },
        # 跨域：基线（首次记录后保留）与回检结果（注入下一轮 check/decide）
        "domain_baseline": domain_base,
        "domain_feedback": domain_feedback,
        "domain_rollback": _domain_rb_new,
        "probe_rejected": _probe_rejected,
        "last_domain": _cur_dom,
        # 一旦发生跨域（进入 C 交叉验证/联调），best 口径改为「全局+本域都看」
        **({"cross_domain_switched": True}
           if (_cur_dom and _last_dom and _cur_dom != _last_dom
               and not state.get("cross_domain_switched")) else {}),
        "err_global": _err_global,
        "layer": _layer,
        "status": "done" if nxt_action == "qa" else "running",
        # 自定义阶段：改写后的 plan 与计数（LangGraph 只保留声明过的字段）
        **({"plan": _plan_upd} if _plan_upd else {}),
        "custom_stage_count": (int(state.get("custom_stage_count", 0))
                               + (1 if _plan_upd and action != "revise_stage_order"
                                  else 0)),
        "revise_stage_count": (int(state.get("revise_stage_count", 0))
                               + (1 if action == "revise_stage_order"
                                  and _plan_upd else 0)),
        **({"visited_stages": _revise_vis} if _revise_vis is not None else {}),
    }
    if _params_sync:
        res["params"] = {**(state.get("params") or {}), **_params_sync}
    # 开关试验记录：下一轮 check 后若误差爆炸，自动回滚（见 decide 开头）
    if switch_applied or mech_applied:
        # 回滚快照必须是「整份参数」，不能只记 mech_comp 的 key：
        # 探索轮里 fit 会改当前 stage 的参数，只恢复配套参数会留下残留
        # （iv_step9 试验 E：rth0/ute 残留 79.93/−2.0，误差停在 0.4478 而非 0.2470）。
        _full_before = {k: v for k, v in (state.get("params") or {}).items()
                        if v is not None}
        _full_before.update(mech_before)      # getp 的实测原值优先
        res["switch_trial"] = {"before": (state.get("switches") or {}) if switch_applied else {},
                               "err": err,
                               "applied": dict(switch_change or {}),
                               # LLM 给的配套参数：既是探索维度，也是回滚依据
                               "explore": sorted(mech_comp),
                               "before_params": _full_before,
                               "rounds": 0,
                               "hypothesis": str(mech.get("hypothesis") or "")[:120],
                               # 预期结果：供探索轮/回滚的决策记忆回看对照
                               "expectation": str(mech.get("expectation") or "")[:160]}
    else:
        res["switch_trial"] = {}

    # 切域时挂起开关试验：explore 参数属于旧域（如 IV 的 ns0acc 被带进 CV），
    # 跨域后它们在新区无响应，继续探索只会白耗 J 与仿真。
    if (nxt_action in ("fit", "check") and nxt_stage is not None
            and 0 <= st < len(stages_now)
            and 0 <= nxt_stage < len(stages_now)):
        _d0_g = _domain_of_stage(
            stages_now[st][0],
            stages_now[st][1] if len(stages_now[st]) > 1 else None)
        _d1_g = _domain_of_stage(
            stages_now[nxt_stage][0],
            stages_now[nxt_stage][1] if len(stages_now[nxt_stage]) > 1 else None)
        if _d0_g != _d1_g and res.get("switch_trial"):
            print(f"[decide] ⏸ 切域 {_d0_g}→{_d1_g}："
                  f"开关试验挂起（explore 不跨域）")
            res["switch_trial"] = {}

    # 开关变化/回滚/reinit：耦合组体检基于旧开关或旧参数点，结果失效 →
    # 统一走 invalidate()（2026-11-05 模块化，替换原来手写的三行清空）。
    if switch_change:
        _cache_inval.append("switch_change")
    if rollback_to_check or action == "rollback":
        _cache_inval.append("rollback")
    for _r in dict.fromkeys(_cache_inval):
        res.update(invalidate(state, _r))
    return res

