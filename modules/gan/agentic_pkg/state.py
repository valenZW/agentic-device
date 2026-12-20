# -*- coding: utf-8 -*-
"""LangGraph 状态载体（从 agentic_gan.py 拆出，行为不变）。"""
from __future__ import annotations

import operator

from typing import Annotated, Any, TypedDict

# ──────────────────────────────────────────────────────────────────
# ① State —— 节点间唯一的数据载体
# ──────────────────────────────────────────────────────────────────
class AgenticState(TypedDict, total=False):
    # Phase 0（只放事实，不放任何预计算指标）
    dataset_profile: dict   # 数据画像：组/轴/页/向量布局
    data_curves: dict       # 数据侧曲线 {"id_vd@vgs=0": [(x,y)...]}
    model_curves: dict      # 模型侧曲线（由 check 导出）
    # Phase 0.5（LLM 规划：定义特征 / 目标 / 护栏 / 开关）
    plan: dict              # {features, feature_to_param, stage_order, objective, guardrails, switches}
    # Phase 1
    switches: dict          # 10 个控制器
    baseline: dict          # {agg, per_page}
    trusted: bool           # 改参数后误差是否真的变化
    # Phase 2
    params: dict
    # Phase 3
    stage: int              # 当前阶段（0..N）
    # Phase 4
    err: float
    per_page: dict
    log_per_page: dict      # 对数域逐曲线误差（Python 侧算；视图误差只给线性）
    log_metrics: dict       # r151：分段对数指标（亚阈有效/底噪、IG 排过零；附加诊断）
    deriv_per_page: dict    # 一阶导数误差（gm/gds；Python 侧差分）
    cds_per_page: dict      # Cds 误差（Python 侧；Cds 视图口径不可信）
    shape: dict
    feature_values: dict    # check 产出：模型侧特征求值结果（decide 指纹/决策记录/save 留档读）
    feature_baseline: dict  # 同一条 expr 在数据侧的值（护栏基线；WebUI 状态栏读它）
    curve_coverage: dict    # 数据侧有、模型侧没仿真的曲线差集
    best_err: float
    best_loss: float       # 综合最优点的 loss（best_params 由它决定，不只 err）
    fit_loss: float        # 目标函数值（误差+特征加权）；与 err 不同
    best_params: dict
    # ── 最优解口径──
    # 初模（A IV / B CV/IG）只按本域最优比较与回滚；
    # 交叉验证/联调/refine/S/PIV 同时看全局估计与本域。
    best_by_domain: dict      # {dom: {err, loss, params, switches, stage, loop}}
    best_global_err: float    # 全域估计（各域误差均值）最优值，仅联调后更新
    cross_domain_switched: bool  # 是否已发生跨域（进入 C 阶段）
    history: Annotated[list, operator.add]   # 累加式 reducer，节点只需返回 [err]
    decisions: Annotated[list, operator.add]      # 已完成决策：observed/action/result/verdict
    failed_attempts: Annotated[list, operator.add]  # 失败/无改善的尝试（verdict=worse/flat）
    param_trail: dict          # 参数轨迹：参数 → [(stage, value)]，最近 5 个不同值
    per_page_history: Annotated[list, operator.add]  # 每轮分页误差（看趋势）
    pending_decision: dict                        # 本轮刚做的决定，结果待 check 验证
    # ⛔ 已删 shape_history（死字段，2026-10-28）：check 写入但全链路从未读取
    loop_count: int
    fingerprints: list
    # 路由
    next_action: str
    last_action: dict       # 上一轮做了什么：{stage, params_before/after, err/features 前后}
    visited_stages: list
    safe_snapshot: dict     # 最近一次「所有 hard 护栏都通过」的参数快照（与参数名无关）
    jacobian_cache: dict
    coupling_scan: dict     # 先验耦合组体检：组 → {effective, direction, step_frac, delta, snapshot}
    scan_domains: list      # r47：已做过耦合组体检的域（每域首次 fit 时只扫本域组）
    groups_merged: bool     # 扫描有效组是否已合并进 stage_order（只做一次）
    refine_done: bool       # 全局微调（refine）阶段是否完成
    switch_trial: dict      # 开关假设试验：{before: {...}, err: ..., applied: {...}}
    jac_proj: dict          # Jᵀr 投影（正=该减小，负=该增大）；fit 产出，decide 复用
    rollback_count: int     # 护栏触发回滚的次数（防止反复回滚）
    reinit_count: int       # LLM 重选初值的次数（上限见 BUDGET["reinit"]）
    reinit_params: dict     # reinit 指定的新初值（init 优先采用）
    switch_count: int       # 机制实验已开张次数（跨切组/回滚累计，BUDGET["switch"] 上限）
    last_execution: dict    # 执行回执：上一轮 LLM 请求 vs 代码实际落地（仅在有差异时非空）
    selected_params: list
    # ── 跨域提参（2026-11-05，docs/domain-extraction-flow-2026-11-05.md）──
    domain_profile: dict        # plan 期的域画像：present/pages/features/conflicts
    domain_errors: dict         # 每轮 check：域 → 域平均误差
    domain_diagnostics: dict    # 每轮 check：每域最差页/残差/门 + worst_domain/gap
    page_guard_violations: list # 每轮 check：页级护栏违反 [{page,before,after}]
    page_diagnostics: dict      # 每轮 check：最差页/趋势/提示参数/页级门（注入 decide）
    page_residuals: dict        # 每轮 check：逐页残差形态（offset_high/low / alternating）
    probe_rejected: dict        # 配套参数探测失败的假设（反馈给下一轮 decide 换路径）
    domain_baseline: dict       # 进入某域时快照：{d: {avg, pages:{page:err}}}
    domain_feedback: dict       # decide：跨域回检结果 {d: {before, after, delta}}
    cross_domain_regression: dict  # r35：S/Pulse 阶段 IV/CV 相对基线的回归 {d:{before,after}}
    s_derive: dict              # r52：S 派生指标（Y/Cap/Ft/Fmax）数据 vs 模型的逐页偏差
    ig_metrics: dict            # r57：IG 对数域逐曲线误差（线性误差被大电流点主导）
    domain_rollback: dict       # 跨域回跳计数 {d: n}（预算防死循环）
    force_joint: list           # 回跳后强制联合网格的参数（共享参数）
    custom_stage_count: int     # LLM 临时自定义阶段的次数（预算防滥用）
    revise_stage_count: int     # LLM 修正整份阶段表的次数（预算防滥用）
    last_domain: str            # 上一轮所在域（用于触发交叉验证）
    err_stage: float            # L1/L2：本域误差（check 按域）
    err_global: float           # L3：全域误差（QA 前 / 域 gate 时计算）
    layer: str                  # 当前决策层级（L1 stage / L2 domain / L3 global）
    resumed: bool               # 由 --resume-state 恢复（init 跳过重算）
    # Phase 5
    qa: dict
    qa_pass: bool
    qa_retry: int
    qa_rmse_normalized: float   # 官方口径：QA 报告 RMS% 的平均（非 error）
    final_card: str             # 交付卡路径，供后续缩放提参继承
    status: str


class AgenticContext(TypedDict, total=False):
    """运行范围的不变上下文（LangGraph 1.x 官方注入方式）。"""
    mcp: Any                # McpClient（或本地后端 HspiceBackend，鸭子类型）
    backend: str            # "hspice"（默认）| "hspice-mcp" | "meqlab"（可选）
    project: str
    model: str
    node: str
    data_path: str
    dry: bool
    model_card: str         # VM 上的模型卡路径（prepare 用）
    source: str             # 数据源名（留空则从数据文件名派生）
    data_scales: dict       # 数据侧各物理量的固定 RMS（归一化尺度，J/投影共用）
    init_params: dict       # 初值覆盖（上一轮最佳参数；仅覆盖 CORE 参数）
