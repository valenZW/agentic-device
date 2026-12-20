# -*- coding: utf-8 -*-
"""路由与装图（从 agentic_gan.py 拆出，行为不变）。"""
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
from agentic_pkg.nodes_setup import *  # noqa: F401,F403
from agentic_pkg.nodes_fit import *  # noqa: F401,F403
from agentic_pkg.nodes_decide import *  # noqa: F401,F403
from agentic_pkg.nodes_close import *  # noqa: F401,F403


def route_after_health(state: AgenticState) -> str:
    """Phase 1.4 的可信性验证失败（参数变化后误差逐位不变）→ 直接终止。
    规程里这是硬判据：仿真没重跑，后续所有拟合都是自欺欺人。"""
    if state.get("trusted") is False:
        print("[route ] ⛔ 仿真不可信（trusted=False）→ 终止流程")
        return "end"
    return "init"


def route_after_fit(state: AgenticState) -> str:
    if state.get("status") == "converged":
        return "qa"
    return "check"


def route_after_decide(state: AgenticState) -> str:
    return state.get("next_action", "fit")


def route_after_qa(state: AgenticState) -> str:
    """QA 不通过 → 回 fit 再挤一轮；最多重试 2 次，防止死循环。"""
    if state.get("qa_pass"):
        return "save"
    # refine 是最后一步；再回 fit 会因为 refine_done 立即返回 converged，
    # 形成 qa→fit→qa 空转。直接交付当前最优。
    if state.get("refine_done"):
        print("[route ] refine 后 QA 未通过 → 交付当前最优")
        return "save"
    if state.get("qa_retry", 0) >= int(cfg("qa", "retry_max", default=2)):
        print(f"[route ] QA 已重试 {state.get('qa_retry')} 次仍未通过 → 交付当前最优")
        return "save"
    print(f"[route ] QA 未通过 → 回 fit 重试（第 {state.get('qa_retry', 0) + 1} 次）")
    return "fit"


def build():
    g = StateGraph(state_schema=AgenticState, context_schema=AgenticContext)
    g.add_node("prepare", prepare_node)
    g.add_node("audit", audit_node)
    g.add_node("plan", plan_node)
    g.add_node("health", health_node)
    g.add_node("init", init_node)
    g.add_node("fit", fit_node, retry_policy=None)
    g.add_node("check", check_node)
    g.add_node("decide", decide_node)
    g.add_node("qa", qa_node)
    g.add_node("save", save_node)

    g.add_edge(START, "prepare")
    g.add_edge("prepare", "audit")
    g.add_edge("audit", "plan")
    g.add_edge("plan", "health")
    g.add_conditional_edges("health", route_after_health, {"init": "init", "end": END})
    g.add_edge("init", "fit")
    g.add_conditional_edges("fit", route_after_fit, {"check": "check", "qa": "qa"})
    g.add_edge("check", "decide")
    g.add_conditional_edges("decide", route_after_decide,
                            {"fit": "fit", "check": "check", "qa": "qa",
                             "reinit": "init", "end": END})
    g.add_conditional_edges("qa", route_after_qa, {"fit": "fit", "save": "save"})
    g.add_edge("save", END)
    return g.compile(checkpointer=InMemorySaver())

