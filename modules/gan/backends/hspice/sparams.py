# -*- coding: utf-8 -*-
"""S 参数域：AC 频率扫描 + 两端口 Y → S（Z0=50Ω）。

口径（2026-12-20 用 T1 真值卡 + MeQLab S 数据逐点核对，RMS≈1e-6）：
  · 两端口方向：port1 = 栅（gate，输入），port2 = 漏（drain，输出）；
    s21 = 漏←栅 正向增益、s12 = 栅←漏 反向隔离、s11 = 栅反射、s22 = 漏反射。
    pms 头虽写 `port=(d,g)`，但数据分量按此标准 FET 方向编号。
  · 热节点：dt 接地（MeQLab 的 S 视图按等温处理，无自热）。
    曾用 1e9Ω 绝热接法，导通态 S21 偏差约 20%。
  · 偏置组合同样批量实例化（每个 (vgs,vds) 条件一个器件副本）。
"""
from __future__ import annotations

import cmath
import math
import re

from .netlist import device, model_head
from .parse import parse_ac_blocks
from .run import classify_error

Z0 = 50.0
S_ORDER = ("s11", "s12", "s21", "s22")


def _parse_key(key: str):
    """`S11r@vds=10;vgs=1` → (comp, part, vgs, vds)。

    MeQLab 视图口径：一页 8 条实/虚分量曲线（r/i），误差按页合并。
    """
    kl = str(key).lower()
    m = re.match(r"(s\d\d)([ri])(?:@|\b)", kl)
    if not m or m.group(1) not in S_ORDER:
        return None
    m_vgs = re.search(r"vgs=([-+0-9.eE]+)", key, re.I)
    m_vds = re.search(r"vds=([-+0-9.eE]+)", key, re.I)
    if not (m_vgs and m_vds):
        return None
    return m.group(1), m.group(2), float(m_vgs.group(1)), float(m_vds.group(1))


def from_data(data_curves: dict) -> dict:
    plans = []
    conds: dict[tuple[float, float], int] = {}   # (vgs, vds) → 索引
    freqs: list[float] | None = None
    for key, pts in data_curves.items():
        parsed = _parse_key(key)
        if not parsed or not pts:
            continue
        comp, part, vgs, vds = parsed
        if freqs is None:
            freqs = [float(x) for x, _y in pts]
        cond = (vgs, vds)
        if cond not in conds:
            conds[cond] = len(conds)
        plans.append({"key": key, "comp": comp, "part": part, "cond": cond})
    return {"plans": plans, "conds": conds, "freqs": freqs}


def simulate(be, plan: dict) -> dict:
    plans = plan["plans"]
    conds = plan["conds"]
    freqs = plan["freqs"]
    if not plans or not conds or not freqs or len(freqs) < 1:
        return {}
    order = sorted(conds.items(), key=lambda kv: kv[1])
    biases = [c for c, _i in order]
    f0, f1, npt = freqs[0], freqs[-1], len(freqs)

    head, w, l = model_head(be)
    lines_a = ["* S batch (VD excitation)", *head]
    lines_b = ["* S batch (VG excitation)", *head]
    for i, (vgs, vds) in enumerate(biases):
        dev = device(f"X{i}", f"d{i}", f"g{i}", f"dt{i}", be.model_name, w, l)
        lines_a.append(dev)
        lines_a.append(f"VD{i} d{i} 0 {vds:.10g} ac 1")
        lines_a.append(f"VG{i} g{i} 0 {vgs:.10g} ac 0")
        lines_a.append(f"rdt{i} dt{i} 0 0")
        lines_b.append(dev)
        lines_b.append(f"VD{i} d{i} 0 {vds:.10g} ac 0")
        lines_b.append(f"VG{i} g{i} 0 {vgs:.10g} ac 1")
        lines_b.append(f"rdt{i} dt{i} 0 0")
    for lines in (lines_a, lines_b):
        lines.append(f".ac lin {npt} {f0:g} {f1:g}")
        _append_prints(lines, len(biases))
        lines.append(".end")

    results = []
    for name, text in (("sp_vd", "\n".join(lines_a) + "\n"),
                       ("sp_vg", "\n".join(lines_b) + "\n")):
        lis = be.runner.run(text, timeout=1800)
        blocks = parse_ac_blocks(lis, 4)
        if len(blocks) != len(biases):
            classify_error(lis, name)
            raise RuntimeError(
                f"S 参数表块数 {len(blocks)} ≠ 条件数 {len(biases)}")
        results.append(blocks)

    # 每条件每频点：Y → S → |S|
    s_by_cond: list[dict[float, tuple]] = []
    for i in range(len(biases)):
        rows_a = results[0][i]   # [(f, md, pd, mg, pg)]
        rows_b = results[1][i]
        smap = {}
        for (fa, md, pd, mg, pg), (fb, jd, jpd, jg, jpg) in zip(rows_a, rows_b):
            f = round(fa, 3)
            i_vd = cmath.rect(md, math.radians(pd))      # VD 激励
            i_vg = cmath.rect(mg, math.radians(pg))
            j_vd = cmath.rect(jd, math.radians(jpd))     # VG 激励
            j_vg = cmath.rect(jg, math.radians(jpg))
            # 器件端电流 = -i(源)；Y_ij = I_i/V_j（端口1=g，端口2=d）
            #   VG 激励（port1）：j_vg → Y11，j_vd → Y21
            #   VD 激励（port2）：i_vg → Y12，i_vd → Y22
            y11 = -j_vg
            y12 = -i_vg
            y21 = -j_vd
            y22 = -i_vd
            m11, m12 = 1 - Z0 * y11, -Z0 * y12
            m21, m22 = -Z0 * y21, 1 - Z0 * y22
            p11, p12 = 1 + Z0 * y11, Z0 * y12
            p21, p22 = Z0 * y21, 1 + Z0 * y22
            det = p11 * p22 - p12 * p21
            q11, q12, q21, q22 = (p22 / det, -p12 / det,
                                  -p21 / det, p11 / det)
            smap[f] = (m11 * q11 + m12 * q21, m11 * q12 + m12 * q22,
                       m21 * q11 + m22 * q21, m21 * q12 + m22 * q22)
        s_by_cond.append(smap)

    cidx = {c: j for j, c in enumerate(S_ORDER)}
    out = {}
    for p in plans:
        j = cidx[p["comp"]]
        want_real = p["part"] == "r"
        smap = s_by_cond[conds[p["cond"]]]
        pts = []
        for f in freqs:
            fk = round(f, 3)
            if fk not in smap:
                fk = min(smap, key=lambda x: abs(x - fk))
            val = smap[fk][j]
            pts.append((f, val.real if want_real else val.imag))
        out[p["key"]] = pts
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