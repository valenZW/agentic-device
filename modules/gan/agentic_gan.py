"""
AgenticDevice-GaN —— GaN HEMT 紧凑模型提参 Agent（LangGraph 编排）。

执行后端（--backend）：
    hspice   默认。本地 HSPICE（--model-card 必需）。IV/CV/S 参数曲线在本地
             仿真，误差用 Python 侧口径；QA 用本地逐页 RMS 判定
    hspice-mcp  可选。同一本地后端经 MCP stdio 子进程运行（需安装 mcp 包）
    meqlab   可选。MCP/8082 连 MeQLab（商业软件；仿真/视图误差/QA 全链路）

节点 ↔ 阶段（实现在 agentic_pkg/nodes_*.py）：
    prepare Phase -1 环境准备（工程/模型源/数据源，或本地后端初始化） A
    audit   Phase 0  数据审计（转折点判读、效应判定）      A 纯代码
    plan    Phase 0.5 提参规划（特征/阶段表/护栏）          LLM
    health  Phase 1  模型体检（开关、基线、仿真可信性）    A
    init    Phase 2  初值辨识（从数据，不扫描）            A
    fit     Phase 3  迭代拟合（按阶段选参数组 → optimize）  A
    check   Phase 4  校验（分页误差 + 转折点）             A
    decide  Phase 4  决策（停滞/形状/换组）                B（规则 + LLM）
    qa      Phase 5  QA（本地 RMS；MeQLab 可选 start_qa）   A
    save    Phase 5  交付（复制模型卡 / 导出 .lib）         A

用法：
    python agentic_gan.py [--project my_run] [--data <路径>]
        [--backend hspice --model-card <card.lib>]
    --dry 只跑到 check 就停（不调 optimize，用于验证图结构）
"""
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
import operator
from typing import Annotated, Any, TypedDict
from agentic_pkg.config import (  # 拆分模块
    AGENT_VERSION, VM_TARGET, VM_SSH_KEY, VM_MCP_URL,
    cfg, _quiet_mode, _load_env_file, _ENV_ORIGIN, BUDGET, _EXPLORE_MAX)
from agentic_pkg.mcp import McpClient  # 拆分模块
from agentic_pkg.curves import (  # 拆分模块
    parse_error, _pulse_wave_pwl, load_curves, build_curve_digest,
    _interp, rms_errors_by_page, _page_of_curve, _domain_of_page, _is_iv_current)
import agentic_pkg.core as _core_mod  # 执行核心（评估/J/搜索等）
from agentic_pkg.core import *  # noqa: F401,F403
from agentic_pkg.graph import *  # noqa: F401,F403  （节点 / 路由 / 装图）
from agentic_pkg.knowledge import (  # 拆分模块
    kb_params, param_catalog_for_llm, _load_combo_doc, load_combos,
    _coupling_hint_text, _families_from_facts, reference_order, _domain_of_stage, DOMAIN_PARAMS, _domain_of_params)
from agentic_pkg.state import AgenticState, AgenticContext  # 拆分模块
from agentic_pkg.prompts import (  # 拆分模块
    DECIDE_METRIC_HINT, PLAN_PROMPT, PICK_PROMPT, DECIDE_PROMPT)
from agentic_pkg import log_i18n  # 日志英文映射（en 模式）

os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
os.environ.setdefault("no_proxy", "127.0.0.1,localhost")

from langchain_anthropic import ChatAnthropic
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

sys.stdout.reconfigure(encoding="utf-8")


async def main():
    """入口：参数解析 → 后端选择 → 装图 → 运行。"""
    root = __import__("pathlib").Path(__file__).resolve().parent
    log_i18n.install()
    if not _quiet_mode():
        print(f"agent version：{AGENT_VERSION}（docs/VERSIONS.md）")
    for env_name in ("llm.env",):
        p = root / env_name
        if p.exists():
            _load_env_file(str(p))
    _m = os.environ.get("AGENTIC_GAN_LLM_MODEL", "?")
    _src = _ENV_ORIGIN.get("AGENTIC_GAN_LLM_MODEL") or "shell/env"
    print(f"LLM 配置：实际生效 model={_m}（来源 {_src}）")
    project = "run"
    data = ""
    for i, a in enumerate(sys.argv):
        if a == "--project" and i + 1 < len(sys.argv):
            project = sys.argv[i + 1]
        if a == "--data" and i + 1 < len(sys.argv):
            data = sys.argv[i + 1]
    if not data:
        print("✗ 需要 --data <data.pms>")
        return 2
    dry = "--dry" in sys.argv
    _core_mod._DATA_PATH_GLOBAL = data
    # 初值覆盖：AGENTIC_GAN_INIT_PARAMS 指向 JSON（上一轮最佳参数）或内联 JSON。
    # 这是【显式一次性入口】，不设就不启用；且必须带 _device 指纹——
    # 跨器件沿用旧初值等于带答案跑，一律拒绝（见 _device_fingerprint）。
    init_params = {}
    _ip_env = (os.environ.get("AGENTIC_GAN_INIT_PARAMS") or "").strip()
    if _ip_env:
        try:
            if _ip_env.startswith("{"):
                _raw = json.loads(_ip_env)
            else:
                with open(_ip_env, encoding="utf-8") as f:
                    _raw = json.load(f)
            _want = _raw.get("_device") or {}
            _have = _device_fingerprint(data)
            if not _want:
                print("!! 初值文件缺少 _device 指纹 → 拒绝加载，按默认流程跑")
                _raw = {}
            else:
                _bad = [k for k, v in _want.items()
                        if (float(v) if isinstance(v, (int, float)) else v)
                        != (float(_have.get(k)) if isinstance(_have.get(k), (int, float))
                            else _have.get(k))]
                if _bad:
                    print(f"!! 初值器件指纹不符 {_bad} → 拒绝加载")
                    print(f"   初值：{_want}")
                    print(f"   数据：{_have}")
                    _raw = {}
                else:
                    print(f"初值器件指纹核对通过：{_have}")
            _clean = {}
            for k, v in _raw.items():
                if str(k).startswith("_"):
                    continue
                try:
                    _clean[str(k)] = float(v)
                except (TypeError, ValueError):
                    print(f"         跳过非数值初值 {k}={v!r}")
            init_params = _clean
            if init_params:
                print(f"初值来源：{_ip_env[:80]}  共 {len(init_params)} 个参数")
        except Exception as e:
            print(f"!! 初值读取失败，忽略：{e}")
            init_params = {}
    # 后端选择：hspice（默认，本地仿真，--model-card 必需）；hspice-mcp 与
    # meqlab（MCP/8082）为可选后端
    backend = "hspice"
    model_card_arg = ""
    for i, a in enumerate(sys.argv):
        if a == "--backend" and i + 1 < len(sys.argv):
            backend = sys.argv[i + 1].strip().lower()
        if a == "--model-card" and i + 1 < len(sys.argv):
            model_card_arg = sys.argv[i + 1]
    if backend in ("hspice", "hspice-mcp"):
        # hspice：进程内直连（默认）；hspice-mcp：同一后端经 MCP stdio 子进程
        # （批量协议，单独进程可复用 VA 编译缓存；安装 mcp 包才可用）。
        if backend == "hspice":
            from backends.hspice import HspiceBackend
            mcp = HspiceBackend(card_path=model_card_arg or None)
        else:
            from backends.hspice.mcp_backend import HspiceMcpBackend
            mcp = HspiceMcpBackend(card_path=model_card_arg or None)
        if not _quiet_mode():
            print("初始化本地 HSPICE 后端 ..." if backend == "hspice"
                  else "初始化本地 HSPICE 后端（MCP 子进程）...")
    else:
        mcp = McpClient()
        if not _quiet_mode():
            print("连接 MCP ...")
    await mcp.connect()
    ctx = AgenticContext(mcp=mcp, backend=backend, project=project,
                     model="MYHEMT_N", node="ASMHEMT_INT",
                     data_path=data, dry=dry,
                     model_card=(model_card_arg
                                 or os.environ.get("AGENTIC_GAN_MODEL_CARD", "")),
                     source=os.environ.get("AGENTIC_GAN_SOURCE", ""),
                     init_params=init_params)
    _core_mod._ACTIVE_CTX = ctx
    app = build()
    # 完整 state 恢复（可选）：AGENTIC_GAN_RESUME_STATE 指向 _state_<proj>.json。
    # 恢复后 prepare 会把参数写回模型、init 跳过重算，从 stage 继续。
    _initial = {}
    # 参数断点（r16）：AGENTIC_GAN_INIT_PARAMS 是用户显式指定的断点，必须**直接生效**——
    # 之前它只作为 init 候选之一参与全域竞争，会被「默认+反推」淘汰
    # （实测：断点参数会被反推候选覆盖）。
    # 这里写入 resumed + params：prepare 写回参数、init 跳过重算、从 stage 0 直接 fit。
    if init_params:
        _initial["resumed"] = True
        _initial["params"] = {k: float(v) for k, v in init_params.items()
                              if isinstance(v, (int, float))}
        print(f"参数断点：直接采用 {len(_initial['params'])} 个参数（跳过 init 竞争）")
    _resume_env = (os.environ.get("AGENTIC_GAN_RESUME_STATE") or "").strip()
    if _resume_env:
        _rp = pathlib.Path(_resume_env)
        if _rp.exists():
            try:
                _initial = json.loads(_rp.read_text(encoding="utf-8"))
                _initial["resumed"] = True
                if not _quiet_mode():
                    print(f"完整 state 恢复：{_resume_env} "
                          f"stage={_initial.get('stage')} err={_initial.get('err')}")
            except Exception as _e:
                print(f"!! 断点 state 读取失败（忽略）：{_e}")
                _initial = {}
        else:
            print(f"!! 断点 state 不存在：{_resume_env}")
    try:
        # 图预算：fit↔check↔decide 每轮 3 步；reinit/机制探索/QA 重试都会消耗它。
        # 50 在 IV 联调里不够（2026-11-01 iv_step4 实测），提到 200（可用环境变量覆盖）。
        final = await app.ainvoke(_initial, config={"configurable": {"thread_id": "agentic_gan"},
                                              # 每轮约 3 个图节点（fit→check→decide），
                                              # loop_limit=100 时至少需要 300+，留余量到 600
                                              "recursion_limit": int(os.environ.get(
                                                  "AGENTIC_GAN_RECURSION_LIMIT", "600"))},
                                  context=ctx)
        print("\n结果：", final.get("status"), "err=", final.get("err"), "shape=", final.get("shape"))
    finally:
        await mcp.close()


if __name__ == "__main__":
    asyncio.run(main())