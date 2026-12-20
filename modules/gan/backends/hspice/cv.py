# -*- coding: utf-8 -*-
"""CV 域：AC 小信号端电流法（C = Im(Y)/ω）。

已验证（拟合卡 vs 基准 CV 数据）：
  · 1 kHz 与 1 MHz 结果逐位一致（低频段电容平坦）；
  · 端电流法即数据口径（ASM-HEMT access 区为纯电阻、结电容默认 0）；
  · 残差来自卡参数未拟合 CV，非方法误差。

性能：批量偏置实例法——一个网表放 N 个器件副本（各偏置独立），
两次激励（VD/VG）即得全部点的 Y 矩阵，一次 AC 覆盖整条 Vds 网格。
"""
from __future__ import annotations

import math
import re

from .netlist import device, model_head
from .parse import parse_ac_blocks
from .run import classify_error

FREQ_HZ = 1e6          # 单频点 1 MHz（与低频段结果一致）
COMP_ORDER = ("cgs", "cgd", "cds")


def _parse_key(key: str):
    """`Cgs@vgs=-6` → (comp, 'vgs', -6)；`Cgd@vds=10` → (comp, 'vds', 10)。"""
    kl = str(key).lower()
    comp = next((c for c in COMP_ORDER if kl.startswith(c)), None)
    if comp is None:
        return None
    m = re.search(r"@vgs=([-+0-9.eE]+)", key)
    if m:
        return comp, "vgs", float(m.group(1))
    m = re.search(r"@vds=([-+0-9.eE]+)", key)
    if m:
        return comp, "vds", float(m.group(1))
    return None


def from_data(data_curves: dict) -> dict:
    """生成扫描计划：每个键的固定偏置 / x 网格，以及去重后的偏置点。"""
    plans = []
    points: dict[tuple[float, float], int] = {}   # (vgs, vds) → 索引
    for key, pts in data_curves.items():
        parsed = _parse_key(key)
        if not parsed or not pts:
            continue
        comp, kind, fixed = parsed
        xs = [float(x) for x, _y in pts]
        vidx = []
        for x in xs:
            p = (fixed, x) if kind == "vgs" else (x, fixed)
            if p not in points:
                points[p] = len(points)
            vidx.append(points[p])
        plans.append({"key": key, "comp": comp, "xs": xs, "vidx": vidx})
    return {"plans": plans, "points": points}


def simulate(be, plan: dict) -> dict:
    plans = plan["plans"]
    points = plan["points"]
    if not plans or not points:
        return {}
    # 偏置点按索引排序
    order = sorted(points.items(), key=lambda kv: kv[1])
    biases = [p for p, _i in order]

    head, w, l = model_head(be)
    lines_a = ["* CV batch (VD excitation)", *head]
    lines_b = ["* CV batch (VG excitation)", *head]
    for i, (vgs, vds) in enumerate(biases):
        dev = device(f"X{i}", f"d{i}", f"g{i}", f"dt{i}", be.model_name, w, l)
        lines_a.append(dev)
        lines_a.append(f"VD{i} d{i} 0 {vds:.10g} ac 1")
        lines_a.append(f"VG{i} g{i} 0 {vgs:.10g} ac 0")
        lines_a.append(f"rdt{i} dt{i} 0 1e9")
        lines_b.append(dev)
        lines_b.append(f"VD{i} d{i} 0 {vds:.10g} ac 0")
        lines_b.append(f"VG{i} g{i} 0 {vgs:.10g} ac 1")
        lines_b.append(f"rdt{i} dt{i} 0 1e9")
    for lines in (lines_a, lines_b):
        lines.append(f".ac lin 1 {FREQ_HZ:g} {FREQ_HZ:g}")
        _append_prints(lines, len(biases))
        lines.append(".end")

    results = []
    for name, text in (("cv_vd", "\n".join(lines_a) + "\n"),
                       ("cv_vg", "\n".join(lines_b) + "\n")):
        lis = be.runner.run(text)
        blocks = parse_ac_blocks(lis, 4)
        if len(blocks) != len(biases) or any(len(b) != 1 for b in blocks):
            classify_error(lis, name)
            raise RuntimeError(
                f"CV 表块异常：期望 {len(biases)} 块 ×1 行，实际 "
                f"{len(blocks)} 块")
        results.append([b[0] for b in blocks])   # (f, md, pd, mg, pg)

    w_omega = 2 * math.pi * FREQ_HZ
    vals = []      # 每点 (cgs, cgd, cds)
    for i in range(len(biases)):
        _f, md, pd, mg, pg = results[0][i]        # VD 激励
        _f2, _md2, _pd2, mg2, pg2 = results[1][i]  # VG 激励
        cdd = -(md * math.sin(math.radians(pd))) / w_omega
        cgd = (mg * math.sin(math.radians(pg))) / w_omega
        cgg = -(mg2 * math.sin(math.radians(pg2))) / w_omega
        vals.append((cgg - cgd, cgd, cdd - cgd))

    # 组装曲线（键与数据一致）
    out = {}
    cidx = {c: j for j, c in enumerate(COMP_ORDER)}
    for p in plans:
        j = cidx[p["comp"]]
        out[p["key"]] = [(x, vals[vi][j]) for x, vi in zip(p["xs"], p["vidx"])]
    return out


def _append_prints(lines: list[str], n: int) -> None:
    vars_ = []
    for i in range(n):
        vars_ += [f"im(VD{i})", f"ip(VD{i})", f"im(VG{i})", f"ip(VG{i})"]
    chunk, first = [], True
    for v in vars_:
        chunk.append(v)
        if len(chunk) == 8:
            lines.append((".print ac " if first else "+ ") + " ".join(chunk))
            chunk, first = [], False
    if chunk:
        lines.append((".print ac " if first else "+ ") + " ".join(chunk))