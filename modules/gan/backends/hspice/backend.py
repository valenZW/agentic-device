# -*- coding: utf-8 -*-
"""HspiceBackend：本地 HSPICE 仿真后端（鸭子类型对齐 McpClient）。

域支持：IV（DC）、CV（AC 小信号）、S 参数（AC + Y→S）、Ig（DC 栅电流）。
接口：setp / getp / call / view_pages / local_curves / probe_* / export_lib。
"""
from __future__ import annotations

import asyncio
import pathlib
import tempfile

from agentic_pkg.core import mixed_errors_by_page, _domain_of_page
from agentic_pkg.config import find_hspice_home

from . import cv as cv_mod
from . import iv as iv_mod
from . import sparams as sp_mod
from .card import export_lib_text, inject_switch_defaults, parse_card
from .run import Runner, UnsimulatablePoint

# backend.py: backends/hspice/ → backends → gan → modules → 开源包根
_DEFAULT_VA = (pathlib.Path(__file__).resolve().parents[4]
               / "tools" / "vendor" / "asmhemt.va")


class HspiceBackend:
    """本地 HSPICE 后端。

    约定：
      · `self.params` 是**当前参数全集**（模型卡参数 + setp 修改值）；
      · 参数变更置 dirty，下一次 view_pages 重新仿真；
      · `view_pages` 返回的 per_page 与 MeQLab 口径一致（逐页 (RMS%+MAX%)/2）。
    """

    # evaluate_point 用它判断「曲线可直接取自后端缓存」，跳过 ssh 导出
    supports_local_curves = True
    # 本地后端没有 MeQLab QA 服务：qa_node 改用本地逐页 RMS 判定
    supports_qa = False

    def __init__(self, card_path: str | None = None,
                 hspice_home: str | pathlib.Path | None = None,
                 va_path: str | pathlib.Path | None = None,
                 workdir: str | pathlib.Path | None = None):
        self.hspice_home = (pathlib.Path(hspice_home) if hspice_home
                            else find_hspice_home())
        self.va_path = pathlib.Path(va_path or _DEFAULT_VA)
        self.workdir = pathlib.Path(workdir or tempfile.mkdtemp(prefix="hspice_be_"))
        self.runner = Runner(self.hspice_home, self.workdir)

        self.card_path = str(card_path) if card_path else None
        self.model_name = "MYHEMT"
        self.params: dict[str, float] = {}
        self.card_w: float | None = None
        self.card_l: float | None = None
        self.geo: dict = {}
        self._curves: dict | None = None
        self._dirty = True
        self._cur: dict = {}          # 与 McpClient._cur 同语义（参数缓存）
        self.suppress_log = False

    # ── 生命周期 ─────────────────────────────────────────────────
    async def connect(self):
        """检查工具链与模型卡；不触发仿真（首次 view_pages 时才跑）。"""
        if not self.runner.com.exists():
            raise RuntimeError(f"HSPICE 未安装：{self.runner.com}")
        if not self.va_path.exists():
            raise RuntimeError(f"Verilog-A 模型缺失：{self.va_path}")
        if self.card_path:
            self.load_card(self.card_path)
        print(f"[hspice] 后端就绪：{self.runner.com}"
              f"（模型卡 {self.card_path or '未加载'}）")

    async def close(self):
        pass

    def load_card(self, path: str | pathlib.Path):
        info = parse_card(path)
        self.card_path = str(path)
        self.model_name = info["model_name"]
        self.params = dict(info["params"])
        self.card_w = info["w"]
        self.card_l = info["l"]
        # 卡片缺开关时按知识库默认值补齐：默认状态=默认值起步，
        # 之后人工锁定 / LLM 选择的开关才能写进 .model 真正生效。
        _added = inject_switch_defaults(self.params)
        if _added:
            print(f"         [hspice] 卡片缺开关，按默认值补齐：{_added}")
        self._dirty = True
        print(f"[hspice] 模型卡已加载：{path}（{len(self.params)} 个参数，"
              f"w={self.card_w} l={self.card_l}）")

    def export_lib(self, path: str | pathlib.Path) -> pathlib.Path:
        """把当前参数导出为 MeQLab/HSPICE 通用 .lib 交付卡。"""
        geo = self.geo or {}
        w = float(geo.get("w") or self.card_w or 1e-3)
        l = float(geo.get("l") or self.card_l or 2.5e-7)
        path = pathlib.Path(path)
        path.write_text(export_lib_text(self.model_name, self.params, w, l),
                        encoding="utf-8")
        return path

    def set_geometry(self, geo: dict):
        """由 prepare 调用：数据 device 的尺寸/温度（w 已是总宽，单位米）。"""
        self.geo = dict(geo or {})
        self._dirty = True

    # ── 参数读写（与 McpClient 同签名）──────────────────────────
    async def setp(self, ctx, p: str, v) -> str:
        try:
            v = float(v)
        except (TypeError, ValueError):
            return f"错误：参数 {p} 的值非数值：{v!r}"
        if self.params and p not in self.params:
            return f"错误：模型卡中没有参数 {p}"
        self.params[p] = v
        self._cur[p] = v
        self._dirty = True
        return "成功"

    async def getp(self, ctx, p: str):
        return self.params.get(p)

    # ── 通用 call（agent 里少量 MeQLab 专属调用在这里降级）──────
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
            # 曲线已在 self._curves（evaluate_point 走 local_curves 分支）
            return "成功"
        # 其余 MeQLab 工程 / 数据源 / QA 方法在本地后端无对应物
        return f"错误：HSPICE 后端不支持 {name}"

    # ── 视图探测（agentic_pkg.mcp 的接口占位）───────────────────
    async def probe_source_pages(self, ctx, src: str, filter_name=None) -> dict:
        return {"mode": "page", "n": 0, "names": [], "source": src}

    async def probe_page_categories(self, ctx, filter_name=None) -> set:
        return set()

    # ── 曲线缓存（evaluate_point 的特征/护栏直接用）─────────────
    def local_curves(self, ctx) -> dict:
        return dict(self._curves or {})

    # ── 误差评估：接口核心 ─────────────────────────────────────
    async def view_pages(self, ctx, profile=None, filter_name=None, domains=None):
        """返回 (agg, per_page)。

        per_page 由本地曲线与数据曲线按页对比得到（mixed_errors_by_page，
        与 MeQLab 视图误差同公式）。domains 给定时只返回这些域的页。
        """
        data = (ctx or {}).get("data_curves") or {}
        if not data:
            return None, {}
        if self._dirty:
            try:
                self._curves = await asyncio.to_thread(self._simulate_all, data)
            except UnsimulatablePoint as e:
                # 参数点非法（如 vdscale 开区间边界 0）→ 该候选不可仿真。
                # 与 MeQLab 的 nan 语义一致：返回失败，搜索层跳过，不中断运行。
                print(f"         [hspice] 参数点不可仿真：{e}")
                self._curves = None
            self._dirty = False
        per = mixed_errors_by_page(self._curves, data,
                                   (ctx or {}).get("curve_pages"))
        if domains:
            per = {p: v for p, v in per.items()
                   if _domain_of_page(p) in set(domains)}
        vals = [float(v) for v in per.values() if isinstance(v, (int, float))]
        agg = sum(vals) / len(vals) if vals else None
        return agg, per

    # ── 内部：各域仿真分派 ──────────────────────────────────────
    def _simulate_all(self, data_curves: dict) -> dict:
        """按数据曲线键识别域 → 各域仿真 → 合并模型侧曲线。"""
        curves: dict[str, list] = {}
        handled = set()
        for name, fn in (("iv", iv_mod), ("cv", cv_mod), ("sp", sp_mod)):
            try:
                p = fn.from_data(data_curves)
            except Exception as e:
                print(f"[hspice] {name} 计划生成失败：{type(e).__name__}: {e}")
                continue
            if not _plan_has_work(p):
                continue
            n0 = self.runner.runs
            try:
                got = fn.simulate(self, p)
            except UnsimulatablePoint:
                raise
            except Exception as e:
                print(f"[hspice] {name} 仿真失败：{type(e).__name__}: {e}")
                continue
            curves.update(got)
            handled.update(got)
            print(f"[hspice] {name}: {len(got)} 条曲线，"
                  f"{self.runner.runs - n0} 次仿真")
        skipped = [k for k in data_curves if k not in handled]
        if skipped:
            print(f"[hspice] ⚠️ 跳过 {len(skipped)} 条未识别曲线：{skipped[:4]}"
                  f"{'…' if len(skipped) > 4 else ''}")
        return curves


def _plan_has_work(plan: dict) -> bool:
    if not isinstance(plan, dict):
        return False
    if plan.get("plans"):
        return True
    return bool(plan.get("out_keys") or plan.get("tr_keys"))