# -*- coding: utf-8 -*-
"""本地 HSPICE 的 MCP 服务端（stdio 传输，批量协议）。

设计要点（与 MeQLab 的逐参数 set_param 协议不同，见 AGENTIC_GAN 文档）：
  · 数据曲线属于整轮常量：`set_data` 只在会话开始时传一次；
  · 热循环只有一次往返：`eval_pages(params_patch, domains)` =
    应用整组参数 → 仿真（脏才跑）→ 服务端算逐页误差 → 连同模型曲线返回；
  · workdir 持久化：VA 编译缓存（.pvadir）跨轮复用。

用法（agent 会自动以 stdio 拉起，无需手动启动）：
    python -m backends.hspice.mcp_server
"""
from __future__ import annotations

import contextlib
import logging
import pathlib
import sys

from mcp.server.fastmcp import FastMCP

from .backend import HspiceBackend

_DEFAULT_WORKDIR = (pathlib.Path(__file__).resolve().parents[4]
                    / "checkpoints" / "sim_work_hspice_mcp")

app = FastMCP("hspice-local")

_ENGINE = {"be": None, "data": {}, "pages": {}}


@contextlib.contextmanager
def _to_stderr():
    """stdio 传输下 stdout 是协议通道，后端日志必须改走 stderr。"""
    with contextlib.redirect_stdout(sys.stderr):
        yield


def _be() -> HspiceBackend:
    be = _ENGINE["be"]
    if be is None:
        raise RuntimeError("会话未初始化：先调用 open_session")
    return be


@app.tool()
def open_session(card_path: str = "", workdir: str = "") -> dict:
    """打开仿真会话：加载模型卡，返回参数全集与尺寸。"""
    with _to_stderr():
        be = HspiceBackend(card_path=card_path or None,
                           workdir=workdir or _DEFAULT_WORKDIR)
        if not be.runner.com.exists():
            raise RuntimeError(f"HSPICE 未安装：{be.runner.com}")
        if not be.va_path.exists():
            raise RuntimeError(f"Verilog-A 模型缺失：{be.va_path}")
        if card_path:
            be.load_card(card_path)
        _ENGINE.update(be=be, data={}, pages={})
        return {"model_name": be.model_name, "params": be.params,
                "w": be.card_w, "l": be.card_l,
                "workdir": str(be.workdir)}


@app.tool()
def load_card(path: str) -> dict:
    """重新加载模型卡（参数全集重置）。"""
    with _to_stderr():
        be = _be()
        be.load_card(path)
        return {"model_name": be.model_name, "params": be.params,
                "w": be.card_w, "l": be.card_l}


@app.tool()
def set_geometry(geo: dict) -> dict:
    """设置数据侧器件尺寸/温度（w/l/t，w 为总宽，单位米）。"""
    with _to_stderr():
        be = _be()
        be.set_geometry(geo)
        return {"ok": True}


@app.tool()
def set_data(data_curves: dict, curve_pages: dict | None = None) -> dict:
    """会话级数据：整轮只传一次（键 → [[x, y], ...]）。"""
    _ENGINE["data"] = data_curves or {}
    _ENGINE["pages"] = curve_pages or {}
    return {"ok": True, "curves": len(_ENGINE["data"])}


@app.tool()
async def eval_pages(params: dict | None = None,
                     domains: list | None = None) -> dict:
    """应用整组参数并评估逐页误差（一次往返完成仿真+误差）。

    返回 {"agg", "per_page", "curves", "runs"}：
      · agg/per_page 与进程内后端同一公式（mixed_errors_by_page）；
      · curves 为当前参数点的模型曲线（供特征/护栏在客户端求值）；
      · runs 是该会话累计 HSPICE 调用次数（便于诊断）。
    """
    with _to_stderr():
        be = _be()
        data = _ENGINE["data"]
        if not data:
            raise RuntimeError("数据未设置：先调用 set_data")
        for k, v in (params or {}).items():
            if be.params and k not in be.params:
                continue          # 未知参数与进程内 setp 一致：忽略
            try:
                be.params[k] = float(v)
            except (TypeError, ValueError):
                continue
            be._dirty = True
        ctx = {"data_curves": data, "curve_pages": _ENGINE["pages"]}
        agg, per = await be.view_pages(
            ctx, None, domains=set(domains) if domains else None)
        curves = be.local_curves(ctx)
        return {"agg": agg, "per_page": per, "curves": curves,
                "runs": be.runner.runs}


@app.tool()
def get_params() -> dict:
    """当前参数值（服务端权威值）。"""
    return dict(_be().params)


@app.tool()
def status() -> dict:
    """会话状态：累计仿真次数、workdir、是否有未仿真的参数改动。"""
    be = _be()
    return {"runs": be.runner.runs, "workdir": str(be.workdir),
            "dirty": bool(be._dirty), "n_params": len(be.params)}


def main() -> None:
    # stdio 传输下 stderr 是日志通道；SDK 的 INFO（Processing request…）
    # 会随 agent 的 stderr 进运行日志，降噪到 WARNING。
    logging.getLogger("mcp").setLevel(logging.WARNING)
    app.run(transport="stdio")


if __name__ == "__main__":
    main()