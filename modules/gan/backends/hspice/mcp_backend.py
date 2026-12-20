# -*- coding: utf-8 -*-
"""HspiceMcpBackend：通过 MCP（stdio）使用本地 HSPICE 的可选后端。

与进程内 HspiceBackend 的鸭子接口一致（setp/getp/view_pages/local_curves/
export_lib/probe_* …），差异只在传输层。批量协议把热循环压到一次往返：

  setp(...) × N（本地缓冲）→ view_pages(...) = 应用整组参数 + 仿真 + 误差
  曲线随之返回并缓存，local_curves() 直接同步读取。

数据曲线只在首次 view_pages 时传给服务端一次（之后按签名判断是否变化）。

启动方式：agentic_gan.py --backend hspice-mcp
服务端命令可用 AGENTIC_GAN_HSPICE_MCP_CMD 覆盖（默认当前解释器 -m ...）。
"""
from __future__ import annotations

import json
import os
import pathlib
import shlex
import sys

from .card import export_lib_text, inject_switch_defaults, parse_card

_MOD_DIR = pathlib.Path(__file__).resolve().parents[2]   # modules/gan


class HspiceMcpBackend:
    """MCP 传输的本地 HSPICE 后端（鸭子类型对齐 McpClient / HspiceBackend）。"""

    supports_local_curves = True
    supports_qa = False

    def __init__(self, card_path: str | None = None,
                 workdir: str | pathlib.Path | None = None,
                 server_cmd: str | None = None):
        self.card_path = str(card_path) if card_path else None
        self.workdir = str(workdir) if workdir else ""
        self.server_cmd = server_cmd or os.environ.get("AGENTIC_GAN_HSPICE_MCP_CMD", "")
        self.suppress_log = False

        # 镜像（与进程内后端同字段）：getp/export_lib 用，不依赖 RPC
        self.params: dict = {}
        self.geo: dict = {}
        self.model_name = "MYHEMT"
        self.card_w = None
        self.card_l = None

        self._session = None
        self._stdio_cm = None
        self._pending: dict = {}           # setp 缓冲，view_pages 时一次下发
        self._curves: dict = {}
        self._data_sig = None
        self._pending_geo = None
        self._pending_card: str | None = None
        self._server_card: str | None = None     # 服务端已加载的卡

    # ── 生命周期 ─────────────────────────────────────────────────
    async def connect(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        if self.server_cmd:
            cmd = shlex.split(self.server_cmd)
        else:
            cmd = [sys.executable, "-m", "backends.hspice.mcp_server"]
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        self._stdio_cm = stdio_client(StdioServerParameters(
            command=cmd[0], args=cmd[1:], env=env, cwd=str(_MOD_DIR)))
        r, w = await self._stdio_cm.__aenter__()
        self._session = ClientSession(r, w)
        await self._session.__aenter__()
        await self._session.initialize()
        res = await self._tool("open_session", {
            "card_path": self.card_path or "", "workdir": self.workdir})
        self._absorb_card(res)
        self._server_card = self.card_path
        print(f"[hspice-mcp] 后端就绪：{res.get('workdir')}"
              f"（模型卡 {self.card_path or '未加载'}）")

    async def close(self):
        try:
            if self._session is not None:
                await self._session.__aexit__(None, None, None)
        finally:
            self._session = None
            if self._stdio_cm is not None:
                await self._stdio_cm.__aexit__(None, None, None)
                self._stdio_cm = None

    # ── 卡片 / 尺寸（同步：本地镜像即可，RPC 延迟到下一次 eval）──
    def load_card(self, path: str | pathlib.Path):
        info = parse_card(path)
        self.card_path = str(path)
        self.model_name = info["model_name"]
        self.params = dict(info["params"])
        inject_switch_defaults(self.params)   # 与服务端同一补齐规则
        self.card_w = info["w"]
        self.card_l = info["l"]
        # 与 open_session 同一张卡时不产生 RPC；换了卡才需要服务端重载
        self._pending_card = (str(path)
                              if str(path) != self._server_card else None)
        print(f"[hspice-mcp] 模型卡已加载：{path}（{len(self.params)} 个参数，"
              f"w={self.card_w} l={self.card_l}）")

    def set_geometry(self, geo: dict):
        self.geo = dict(geo or {})
        self._pending_geo = dict(self.geo)

    def export_lib(self, path: str | pathlib.Path) -> pathlib.Path:
        geo = self.geo or {}
        w = float(geo.get("w") or self.card_w or 1e-3)
        l = float(geo.get("l") or self.card_l or 2.5e-7)
        path = pathlib.Path(path)
        path.write_text(export_lib_text(self.model_name, self.params, w, l),
                        encoding="utf-8")
        return path

    # ── 参数读写（setp 只更新镜像+缓冲，不产生 RPC）────────────────
    async def setp(self, ctx, p: str, v) -> str:
        try:
            v = float(v)
        except (TypeError, ValueError):
            return f"错误：参数 {p} 的值非数值：{v!r}"
        if self.params and p not in self.params:
            return f"错误：模型卡中没有参数 {p}"
        self.params[p] = v
        self._pending[p] = v
        return "成功"

    async def getp(self, ctx, p: str):
        return self.params.get(p)

    # ── 通用 call（与进程内后端同一降级策略）─────────────────────
    async def call(self, name: str, args: dict | None = None,
                   timeout: float = 600, tries: int = 6) -> str:
        args = args or {}
        if name == "set_param":
            return await self.setp(None, str(args.get("param_name")),
                                   args.get("param_value"))
        if name == "get_param":
            v = self.params.get(str(args.get("param_name")))
            return f"值：{v}" if v is not None else "错误：参数不存在"
        if name == "save_sim_result":
            return "成功"
        return f"错误：HSPICE 后端不支持 {name}"

    async def probe_source_pages(self, ctx, src: str, filter_name=None) -> dict:
        return {"mode": "page", "n": 0, "names": [], "source": src}

    async def probe_page_categories(self, ctx, filter_name=None) -> set:
        return set()

    def local_curves(self, ctx) -> dict:
        return dict(self._curves or {})

    # ── 核心：一次往返完成 参数应用 + 仿真 + 误差 + 曲线 ────────────
    async def view_pages(self, ctx, profile=None, filter_name=None, domains=None):
        data = (ctx or {}).get("data_curves") or {}
        if not data:
            return None, {}
        sig = (id(data), len(data))
        if sig != self._data_sig:
            await self._tool("set_data", {
                "data_curves": {k: [[float(x), float(y)] for x, y in pts]
                                for k, pts in data.items()},
                "curve_pages": dict((ctx or {}).get("curve_pages") or {})})
            self._data_sig = sig
        if self._pending_card:
            res = await self._tool("load_card", {"path": self._pending_card})
            self._absorb_card(res)
            self._server_card = self._pending_card
            self._pending_card = None
        if self._pending_geo is not None:
            await self._tool("set_geometry", {"geo": self._pending_geo})
            self._pending_geo = None
        res = await self._tool("eval_pages", {
            "params": dict(self._pending),
            "domains": sorted(domains) if domains else None})
        self._pending.clear()
        self._curves = res.get("curves") or {}
        return res.get("agg"), (res.get("per_page") or {})

    # ── 内部：MCP 工具调用与结果解析 ────────────────────────────
    async def _tool(self, name: str, args: dict | None = None):
        r = await self._session.call_tool(name, arguments=args or {})
        if getattr(r, "isError", False):
            msg = "；".join(getattr(c, "text", "") for c in (r.content or []))
            raise RuntimeError(f"[hspice-mcp] {name} 失败：{msg[:400]}")
        sc = getattr(r, "structuredContent", None)
        if isinstance(sc, dict):
            return sc
        texts = [getattr(c, "text", "") for c in (r.content or [])]
        body = "\n".join(t for t in texts if t)
        try:
            return json.loads(body) if body else {}
        except Exception:
            raise RuntimeError(f"[hspice-mcp] {name} 返回无法解析：{body[:200]}")

    def _absorb_card(self, res: dict):
        self.params = dict(res.get("params") or {})
        self.model_name = res.get("model_name") or self.model_name
        self.card_w = res.get("w", self.card_w)
        self.card_l = res.get("l", self.card_l)