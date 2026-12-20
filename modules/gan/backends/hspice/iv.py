# -*- coding: utf-8 -*-
"""IV 域：输出特性 / 转移特性（DC 扫描）。"""
from __future__ import annotations

import re

from .netlist import device, model_head
from .parse import parse_dc_tables
from .run import classify_error


def from_data(data_curves: dict) -> dict:
    """从数据曲线键生成扫描计划。

    键格式（Primarius pms 解析后）：
      `id_vd@vgs=<v>`  → 输出特性：vds 扫描，vgs 为外层参数；
      `Id@vds=<v>`     → 转移特性：vgs 扫描，vds 为外层参数。
    """
    out_keys: dict[float, str] = {}
    # vds 值 → (数据键, 是否栅电流曲线)
    tr_keys: dict[float, tuple[str, bool]] = {}
    xgrid: list[float] | None = None
    xgrid_tr: list[float] | None = None
    for key, pts in data_curves.items():
        if not pts:
            continue
        # CV/S 键也带 @vgs=，必须先排除
        if str(key).lower().startswith(("cgs", "cgd", "cds",
                                        "s11", "s12", "s21", "s22")):
            continue
        is_ig = str(key).lower().startswith("ig@")
        if not is_ig and re.search(r"@vgs\s*=\s*[-+0-9.eE]+", key, re.I):
            out_keys[float(re.search(r"@vgs\s*=\s*([-+0-9.eE]+)",
                                     key, re.I).group(1))] = key
            if xgrid is None:
                xgrid = [float(x) for x, _y in pts]
            continue
        m = re.search(r"@vds\s*=\s*([-+0-9.eE]+)", key, re.I)
        if m and (is_ig or not re.search(r"@vgs\s*=", key, re.I)):
            tr_keys[float(m.group(1))] = (key, is_ig)
            if xgrid_tr is None:
                xgrid_tr = [float(x) for x, _y in pts]
    return {"out_keys": out_keys, "tr_keys": tr_keys,
            "xgrid": xgrid, "xgrid_tr": xgrid_tr}


def grid_args(xs: list[float]) -> tuple[float, float, float] | None:
    """网格 → (start, stop, step)；数据非均匀时取近似均匀网格。"""
    xs = sorted(set(round(x, 9) for x in xs))
    if len(xs) < 2:
        return None
    diffs = [b - a for a, b in zip(xs, xs[1:]) if b - a > 1e-12]
    if not diffs:
        return None
    dx = min(diffs)
    span = xs[-1] - xs[0]
    n = int(round(span / dx)) + 1
    if abs(xs[-1] - (xs[0] + dx * (n - 1))) > dx * 0.25:
        dx = span / max(1, len(xs) - 1)
    return xs[0], xs[-1], dx


def simulate(be, plan: dict) -> dict:
    """跑 HSPICE，返回模型侧曲线（键与数据一致，y = −i(VD)）。"""
    out_keys = plan["out_keys"]
    tr_keys = plan["tr_keys"]
    curves: dict[str, list] = {}
    if out_keys and plan["xgrid"]:
        curves.update(_out_family(be, out_keys, plan["xgrid"]))
    if tr_keys and plan["xgrid_tr"]:
        curves.update(_transfers(be, tr_keys, plan["xgrid_tr"]))
    return curves


def _out_family(be, out_keys: dict[float, str],
                xgrid: list[float]) -> dict[str, list]:
    """输出特性族：`.dc VD x0 x1 dx VG v0 v1 dv`（一次嵌套扫描）。"""
    gx = grid_args(xgrid)
    gv = grid_args(list(out_keys))
    if gx is None or gv is None:
        return {}
    head, w, l = model_head(be)
    dc = (f".dc VD {gx[0]:.10g} {gx[1]:.10g} {gx[2]:.10g} "
          f"VG {gv[0]:.10g} {gv[1]:.10g} {gv[2]:.10g}")
    text = "\n".join([
        "* IV out-family",
        *head,
        device("XD", "d", "g", "dt", be.model_name, w, l),
        "VD d 0 0.0", "VG g 0 -5.0",
        # 热节点近似浮空：数据带自加热（shmod=1）生成，强制 0V 会让
        # vds=40V 的电流偏大 ~2.5 倍（2026-12-17 实测）。
        "rdt dt 0 1e9",
        dc, ".print dc i(VD)", ".end",
    ]) + "\n"
    lis = be.runner.run(text)
    segs = parse_dc_tables(lis)
    if not segs or not any(s["rows"] for s in segs):
        classify_error(lis, "iv_out_family")
        print("[hspice] ⚠️ iv_out_family：无有效 DC 表")
        return {}
    out = {}
    sim_vgs = sorted({s["value"] for s in segs})
    for vgs, key in out_keys.items():
        if not sim_vgs:
            continue
        near = min(sim_vgs, key=lambda v: abs(v - vgs))
        if abs(near - vgs) > max(gv[2] * 0.5, 1e-9):
            continue
        seg = next(s for s in segs if s["value"] == near)
        out[key] = [(x, -i) for x, i in seg["rows"]]
    return out


def _transfers(be, tr_keys: dict[float, tuple[str, bool]],
               xgrid_tr: list[float]) -> dict[str, list]:
    """转移特性族：`.dc VG x0 x1 dx VD v0 v1 dv`（Vds 为外层参数）。

    数据 vds 非均匀（如 1/10/28/40）时，外层用细网格（步长 = min(1, 最小
    间隔)）覆盖，再按最近外层对齐——一次仿真代替逐点 4 次调用。
    Ig 曲线（键 `Ig@vds=`）需打印 i(VG)，单独一个网表。
    """
    gx = grid_args(xgrid_tr)
    if gx is None or not tr_keys:
        return {}
    vds_vals = sorted(tr_keys)
    dv = min(1.0, min((b - a for a, b in zip(vds_vals, vds_vals[1:])),
                      default=1.0))
    outer = (vds_vals[0], vds_vals[-1], dv)
    out: dict[str, list] = {}
    for ig in (False, True):
        group = {v: k for v, (k, is_ig) in tr_keys.items() if is_ig == ig}
        if not group:
            continue
        head, w, l = model_head(be)
        dc = (f".dc VG {gx[0]:.10g} {gx[1]:.10g} {gx[2]:.10g} "
              f"VD {outer[0]:.10g} {outer[1]:.10g} {outer[2]:.10g}")
        text = "\n".join([
            "* IV transfer family",
            *head,
            device("XD", "d", "g", "dt", be.model_name, w, l),
            "VD d 0 0.0", "VG g 0 -5.0",
            "rdt dt 0 1e9",
            dc, f".print dc i({'VG' if ig else 'VD'})", ".end",
        ]) + "\n"
        lis = be.runner.run(text)
        segs = parse_dc_tables(lis)
        if not segs or not any(s["rows"] for s in segs):
            classify_error(lis, "iv_tr_family")
            continue
        sim_vds = sorted({s["value"] for s in segs})
        for vds, key in group.items():
            if not sim_vds:
                continue
            near = min(sim_vds, key=lambda v: abs(v - vds))
            if abs(near - vds) > max(outer[2] * 0.5, 1e-9):
                continue
            seg = next(s for s in segs if s["value"] == near)
            out[key] = [(x, -i) for x, i in seg["rows"]]
    return out