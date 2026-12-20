# -*- coding: utf-8 -*-
"""节点：qa / save（从 agentic_gan.py 拆出，行为不变）。"""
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
from agentic_pkg.core import _ROOT_DIR  # 私有名不被 * 导入，显式取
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


async def _qa_local(state, ctx, mcp) -> dict:
    """本地后端（无 MeQLab QA 服务）：用 Python 侧逐页 RMS 直接判定。

    与官方口径对齐的部分：RMSE/max|y_data|（`rms_errors_by_page`）逐页平均。
    不覆盖的部分：QA 报告里的器件参数级检查（Spec/VbSpec 页）没有替代物。
    """
    target = float(cfg("qa", "target_max_pct", default=10.0)) / 100.0
    _mc = state.get("model_curves") or {}
    _dc = (state.get("data_curves")
           or (ctx or {}).get("data_curves") or {})
    rms = {}
    if _mc and _dc:
        try:
            rms = rms_errors_by_page(_mc, _dc,
                                     page_map=(ctx or {}).get("curve_pages"))
        except Exception as e:
            print(f"          ⚠️ 本地 RMS 计算失败：{type(e).__name__}: {e}")
    vals = list(rms.values())
    rmse = sum(vals) / len(vals) if vals else None
    passed = rmse is not None and rmse <= target
    _txt = "无可用曲线" if rmse is None else f"{rmse * 100:.3f}%"
    print(f"         HSPICE 后端：无 MeQLab QA 服务 → 本地逐页 RMS 判定："
          f"{'✅ 达标' if passed else '❌ 未达标'}（{_txt} ≤ {target * 100:.0f}%）")
    if rms:
        print("         逐页 RMS：" + "，".join(
            f"{k}={v * 100:.2f}%" for k, v in
            sorted(rms.items(), key=lambda kv: -kv[1])[:8]))
    return {"qa": {"backend": "hspice", "rms_by_page": rms,
                   "rmse_normalized": rmse, "target_pct": target * 100.0},
            "qa_rmse_normalized": rmse,
            "qa_pass": passed,
            "qa_retry": state.get("qa_retry", 0),
            "stage": state.get("stage", 0)}


async def qa_node(state: AgenticState, runtime: Runtime) -> dict:
    """Phase 5：QA —— 执行、导出报告、解析结果。"""
    ctx = runtime.context
    mcp: McpClient = ctx["mcp"]
    print("[qa    ] Phase 5 · QA")
    if getattr(mcp, "supports_qa", True) is False:
        return await _qa_local(state, ctx, mcp)
    # r52：QA 前自算摘要（Y/Cap/Ft/Fmax），与官方 QA 的 Spec 页交叉核对；
    #   自算是派生量口径，官方以 |S| 与 Spec 表为准，只用于提前定位问题。
    _sd = state.get("s_derive") or {}
    if _sd:
        _flat = [(k, v) for src in _sd.values() for k, v in (src or {}).items()
                 if isinstance(v, dict)]
        def _worst(key):
            _c = [(abs(v[key]), k, v[key]) for k, v in _flat
                  if isinstance(v.get(key), (int, float))]
            return max(_c) if _c else None
        _parts = []
        for _fk, _lab in (("cgd_lf", "Cgd"), ("cgs_lf", "Cgs"),
                          ("ft_ghz", "Ft"), ("fmax_ghz", "Fmax")):
            _w = _worst(_fk)
            if _w:
                _parts.append(f"{_lab} {_w[0]:.0%}@{_w[1]}")
        if _parts:
            print(f"         [S派生] 自算最差：{'；'.join(_parts)}"
                  "（交叉核对官方 Spec 页）")
    await mcp.view_pages(ctx, state.get("dataset_profile"))
    out = await mcp.call("start_qa", {})
    m = re.search(r"([0-9a-fA-F-]{8,})", out)
    jid = m.group(1) if m else None
    res = "BUSY"
    if jid:
        for _ in range(120):
            await asyncio.sleep(3)
            stt = await mcp.call("get_job_status", {"job_id": jid})
            if "DONE" in stt or "FAILED" in stt:
                res = stt
                break
    print(f"         {res.strip().replace(chr(10), ' ')[:100]}")

    # 导出报告并解析（评分依赖 QA 结果）
    report = {}
    try:
        import pathlib
        import subprocess
        remote = f"/tmp/MeqlabProjects/{ctx['project']}/user/qa_agent.xlsx"
        await mcp.call("dump_report", {"path": remote})
        local = _ROOT_DIR / "checkpoints" / f"qa_{ctx['project']}.xlsx"
        local.parent.mkdir(exist_ok=True)
        r = subprocess.run(
            ["scp", "-i", str(VM_SSH_KEY),
             "-o", "StrictHostKeyChecking=no", f"{VM_TARGET}:{remote}", str(local)],
            capture_output=True, text=True, timeout=60)
        if local.exists():
            report = parse_qa_xlsx(local)
            print(f"         报告 → {local.name}  sheets={report.get('sheets')}  "
                  f"worst={report.get('worst_pct')}%")
            kinds = set((report.get("sheet_kinds") or {}).values())
            miss = [k for k in ("ErrMonitor", "Spec", "VbSpec") if k not in kinds]
            if miss:
                print(f"         ⚠️ QA 报告缺少 {miss} 页 —— "
                      "器件参数级检查没有参与判定")
        else:
            print(f"         ⚠️ 报告复制失败：{r.stderr[:80]}")
    except Exception as e:
        print(f"         ⚠️ QA 报告解析失败：{type(e).__name__} {str(e)[:80]}")

    # 异常报告兜底：全组 MAX≈100% 且 RMS 全高 → 视图可能未就绪（iv_step12
    # 实测：agent 运行时出过 [50.1,100,...]，同一工程静态复现却正常）。
    # 重跑一次 view → start_qa → dump_report，用新报告。
    _mx = report.get("max_pcts") or []
    _rms0 = report.get("rms_pcts") or []
    if _mx and all(abs(v - 100.0) < 1.0 for v in _mx) and _rms0 and min(_rms0) > 40:
        print("         ⚠️ QA 报告异常（全组 MAX≈100% 且 RMS 全高）→ 重跑一次")
        try:
            import pathlib
            import subprocess
            await mcp.view_pages(ctx, state.get("dataset_profile"))
            out2 = await mcp.call("start_qa", {})
            m2 = re.search(r"([0-9a-fA-F-]{8,})", out2)
            jid2 = m2.group(1) if m2 else None
            if jid2:
                for _ in range(120):
                    await asyncio.sleep(3)
                    stt = await mcp.call("get_job_status", {"job_id": jid2})
                    if "DONE" in stt or "FAILED" in stt:
                        res = stt
                        break
            remote2 = f"/tmp/MeqlabProjects/{ctx['project']}/user/qa_agent_retry.xlsx"
            await mcp.call("dump_report", {"path": remote2})
            local2 = (_ROOT_DIR
                      / "checkpoints" / f"qa_{ctx['project']}_retry.xlsx")
            subprocess.run(
                ["scp", "-i", str(VM_SSH_KEY), "-o", "StrictHostKeyChecking=no",
                 f"{VM_TARGET}:{remote2}", str(local2)],
                capture_output=True, text=True, timeout=60)
            if local2.exists():
                report = parse_qa_xlsx(local2)
                print(f"         重试报告 rms={report.get('rms_pcts')} "
                      f"max={report.get('max_pcts')}")
        except Exception as e:
            print(f"         ⚠️ QA 重试失败：{type(e).__name__} {str(e)[:80]}")

    # 判定：报告中所有百分比 ≤ 30% 视为通过（正式阈值 10%，此处留重试余量）
    # 判据只用 QA Summary 段的百分比（逐点误差列不计入）
    # 两档判据：target 是内部达标线（保守），abort 是止损线（再跑也没意义）
    # 交付前参数合理性：最终值 vs plan 的数据反推 nominal（官方无区间表）
    _sanity = param_sanity_report(state.get("plan"), state.get("params"))
    if _sanity:
        print("         ⚠️ 参数合理性：以下偏离数据反推 nominal >5×")
        for _it in _sanity:
            print(f"           · {_it['param']}={_it['value']} vs nominal {_it['nominal']}"
                  f"（{_it['ratio']}×）")
    else:
        print("         参数合理性：全部在数据反推 nominal 的 5× 内")

    # 官方口径：Curve_RMSE_normalized = 各视图 RMS% 的平均（Q11：RMS-maxY）。
    # ⚠️ 排除 Cds：官方 DC 细项的 Cap 只列 Cgd/Cgs/Cgg（docs/qa-spec…:46），
    # 而 MeQLab 的 Cds 视图与模型定义不一致（误差 5000%+），计入会爆表。
    _entries = [e for e in (report.get("rms_entries") or [])
                if "cds" not in str(e.get("section", "")).lower()]
    _dropped = len(report.get("rms_entries") or []) - len(_entries)
    _rms = ([e["rms"] for e in _entries] if _entries
            else (report.get("rms_pcts") or []))
    if _dropped:
        print(f"         官方 RMS 统计：排除 {_dropped} 个 Cds 视图（官方不计分）")
    rmse_norm = (sum(_rms) / len(_rms) / 100.0) if _rms else None
    if rmse_norm is not None:
        print(f"         官方口径 Curve_RMSE_normalized（RMS 平均）= {rmse_norm:.4f}"
              f" → 若 QA 全过，Card≈{1 - min(rmse_norm, 1.0):.3f}")

    target = float(cfg("qa", "target_max_pct", default=10.0))
    abort = float(cfg("qa", "abort_max_pct", default=30.0))
    worst = report.get("worst_pct") if report.get("summary_pcts") else None
    # ⚠️ 官方判据（11-02 Q11）：Curve_RMSE_normalized = QA 报告 RMS% 的平均，
    # 不是 MAX%。此前用 worst_pct（MAX）判定，与官方口径不一致且偏保守。
    rms_avg_pct = (rmse_norm * 100.0) if rmse_norm is not None else None
    passed = rms_avg_pct is not None and rms_avg_pct <= target
    hopeless = rms_avg_pct is None or rms_avg_pct > abort
    retry = state.get("qa_retry", 0)
    _worst_txt = f"；最差 MAX {worst:.2f}%" if worst is not None else ""
    if passed:
        print(f"         QA 判定：✅ 达标（官方 RMS 平均 {rms_avg_pct:.2f}% ≤ "
              f"{target:.0f}%{_worst_txt}）")
    else:
        retry += 1
        if rms_avg_pct is not None:
            print(f"         QA 判定：❌ 未达标（官方 RMS 平均 {rms_avg_pct:.2f}% > "
                  f"{target:.0f}%{_worst_txt}"
                  f"{'，已超止损线 ' + format(abort, '.0f') + '%' if hopeless else ''}，"
                  f"累计重试 {retry}）")
        else:
            print(f"         QA 判定：❌ 报告里没有可解析的 RMS%，累计重试 {retry}")
    return {"qa": {"raw": res, "report": report,
                   "max_pct": worst, "target_pct": target,
                   "abort_pct": abort, "hopeless": hopeless,
                   "rmse_normalized": rmse_norm,
                   "param_sanity": _sanity},
            "qa_rmse_normalized": rmse_norm,
            "qa_pass": passed, "qa_retry": retry,
            "stage": state.get("stage", 0)}


async def save_node(state: AgenticState, runtime: Runtime) -> dict:
    """Phase 5：交付 —— 复制模型卡 + 参数快照。

    注意：save_model 的 path 会被静默忽略（坑表 §C），所以从工程目录直接复制。
    """
    ctx = runtime.context
    mcp: McpClient = ctx["mcp"]
    print("[save  ] Phase 5 · 交付")

    # 交付保护：当前误差明显差于历史最优时，回滚到最优再交付。
    # 这既不是搜索目标，也不是护栏 —— 只保证交出去的不是历史最差的解。
    # 口径改为「全域估计」（各域误差均值）vs 「全局最优」，
    # 不能用当前域的 err 去比另一域的最优（初模 err 不可比）。
    err_now = _global_err_estimate(state, None, None)
    # 只用全局最优（联调后更新）。初模的 best_err 是本域口径，不能拿来
    # 判「当前是否更差」；best_params 可能是 init 兜底，也不该按它回滚。
    err_best = state.get("best_global_err")
    if (err_now is not None and err_best is not None
            and err_best < 1e8 and err_now > err_best * 1.3):
        bp = state.get("best_params") or {}
        if bp:
            for k, v in bp.items():
                if v is not None:
                    await mcp.setp(ctx, k, v)
            print(f"         ⚠️ 当前全域估计={err_now:.4f} 比最优 {err_best:.4f}"
                  f" 差 >30% → 回滚后交付")
    elif not state.get("best_params"):
        # 没有全局最优（例如从未跨域）：按域顺序合并各域最优参数后交付。
        _merged_bd = {}
        for _d, _b in (state.get("best_by_domain") or {}).items():
            _merged_bd.update((_b or {}).get("params") or {})
        if _merged_bd:
            for k, v in _merged_bd.items():
                if v is not None:
                    await mcp.setp(ctx, k, v)
            print(f"         ◆ 无全局最优 → 合并各域最优交付"
                  f"（{len(_merged_bd)} 个参数）")

    keys = ["voff", "nfactor", "eta0", "vdscale", "u0", "ua", "vsat",
            "rsc", "rdc", "rth0", "ute", "lambda", "thesat", "tbar",
            "rdsmod", "shmod", "trapmod", "gatemod",
            "fp1mod", "fp2mod", "fp3mod", "fp4mod",
            # r18：CV 参数此前不在白名单 → 交付快照缺 cgso/cgdo/cgdl 等，
            # 无法从快照复现最终模型（内部实验 实测 live 有、交付快照没有）。
            "cgso", "cgdo", "cgdl", "cdso", "vdsatcv", "cdscd"]
    # r73：IG 参数同样必须在交付快照里（save 只导出白名单，漏了就无法复现模型）
    for _p in ig_param_group():
        if _p not in keys:
            keys.append(_p)
    # r77：配置锁定的模型参数（tbar/epsilon/lsg/ldg…）也必须进交付快照，
    # 否则快照无法复现最终模型（白名单此前只覆盖了 tbar）。
    for _p in ((ctx or {}).get("fixed_params") or {}):
        if _p not in keys:
            keys.append(_p)
    params = {p: await mcp.getp(ctx, p) for p in keys}

    import pathlib
    import subprocess
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = _ROOT_DIR / "checkpoints"
    out_dir.mkdir(exist_ok=True)
    key_path = VM_SSH_KEY
    lib_dst = out_dir / f"agent_{ts}_{ctx['project']}.lib"
    if getattr(mcp, "supports_qa", True) is False and hasattr(mcp, "export_lib"):
        # 本地后端：没有远端工程可复制，直接把当前参数导出成 .lib 交付卡
        try:
            mcp.export_lib(lib_dst)
        except Exception as e:
            print(f"         ⚠️ 交付卡导出失败：{type(e).__name__}: {e}")
        saved = lib_dst.exists()
        print(f"         模型卡 → {lib_dst.name}" if saved
              else "         ⚠️ 交付卡导出失败")
    else:
        # 不写死 model/0：工程里可能有多个模型源，取最新生成的那个。
        # r18：工程根有两个候选——MeQLab 真实工程在 ~/MeqlabProjects/<proj>
        # （内含 model/0/*.lib），/tmp/MeqlabProjects/<proj> 只是 agent 的上传暂存
        # 目录（只有 user/）。旧版只查 /tmp → 内部实验 交付时模型卡复制失败。
        remote_file = ""
        for _root in ("/home/{user}/MeqlabProjects", "/tmp/MeqlabProjects"):
            _rg = _root.format(user=VM_TARGET.split("@")[0]) + \
                  f"/{ctx['project']}/model/*/*.lib"
            ls = subprocess.run(
                ["ssh", "-i", str(key_path), "-o", "StrictHostKeyChecking=no",
                 VM_TARGET, f"ls -t {_rg} 2>/dev/null | head -1"],
                capture_output=True, text=True, timeout=30)
            remote_file = (ls.stdout or "").strip()
            if remote_file:
                break
        if remote_file:
            r = subprocess.run(
                ["scp", "-i", str(key_path), "-o", "StrictHostKeyChecking=no",
                 f"{VM_TARGET}:{remote_file}", str(lib_dst)],
                capture_output=True, text=True, timeout=60)
            err = (r.stderr or "")[:100]
        else:
            err = "两个工程根下都没找到 model/*/*.lib"
        saved = lib_dst.exists()
        print(f"         模型卡 → {lib_dst.name}" if saved else f"         ⚠️ 复制失败：{err}")

    # END 前统一算一次对数误差（官方 DC 细项要求线性 + 对数双覆盖）。
    # 用最后一次 check 导出的模型曲线；若 save 回滚到 best，曲线与最终卡
    # 可能略有偏差（只在误差劣化 >30% 时才回滚）。
    _log_per = log_domain_errors(state.get("model_curves"), state.get("data_curves"))
    if _log_per:
        print("         对数误差（RMSE(log10)/max|log10 y|）："
              + "，".join(f"{k}={v:.4f}" for k, v in
                          sorted(_log_per.items(), key=lambda kv: -kv[1])[:6]))

    snap = out_dir / f"agent_{ts}_{ctx['project']}_params.json"
    snap.write_text(json.dumps({
        "project": ctx["project"], "timestamp": ts,
        "err": state.get("err"), "per_page": state.get("per_page"),
        "shape": state.get("shape"), "baseline": state.get("baseline"),
        "params": params, "history": state.get("history"),
        "visited_stages": state.get("visited_stages"),
        # ── 审计链路：把 LLM 定义的特征与求值结果一并留档 ──
        "feature_values": state.get("feature_values"),
        "log_per_page": _log_per,
        "plan_features": (state.get("plan") or {}).get("features"),
        "switches": state.get("switches"),
        "plan_switches": (state.get("plan") or {}).get("switches"),
        "trusted": state.get("trusted"),
        "selected_params": state.get("selected_params"),
        "best_err": state.get("best_err"),
        "best_params": state.get("best_params"),
        "qa": state.get("qa"),
        "qa_pass": state.get("qa_pass"),
        "qa_retry": state.get("qa_retry"),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"         参数快照 → {snap.name}")
    print(f"         最终聚合={state.get('err')}  形状={state.get('shape')}")
    print(f"         {_token_report()}")
    return {"status": "success",
            "final_card": str(lib_dst) if saved else ""}

