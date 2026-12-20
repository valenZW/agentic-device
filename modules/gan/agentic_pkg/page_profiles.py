# -*- coding: utf-8 -*-
"""数据页画像（Page Profile）：把不同 .pms 组织方式统一成可选择的"角色"。

目的：模板/特征不依赖具体曲线名（Id@vds=1 / ids_vds_vgs / cgs_vds10 …），
只依赖语义角色（transfer / output / ig / cv_vgs / cv_vds / s / pulse）
与偏置条件。换一种数据组织方式，只需扩展本文件的解析规则。

profile 以「曲线」为单位（一页可含多条曲线，如 id_vd 的多个 Vgs）：
    {"curve": "Id@vds=1", "page": "Id_Vg@1", "role": "transfer",
     "kind": "Id", "x": "Vgs", "fixed": {"vds": 1.0},
     "n": 76, "x_range": [-5, 2.5], "y_range": [1e-12, 0.228],
     "y_max": 0.228, "monotone": 0.9}
"""
from __future__ import annotations

import math
import re

_NUM_RE = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"

# (role, pattern, kind group, x axis, fixed-key)
# (role, pattern, kind, x axis, fixed-key, fixed-group)
_RULES = [
    ("transfer", re.compile(rf"^Id@vds=({_NUM_RE})$", re.I), "Id", "Vgs", "vds", 1),
    ("ig", re.compile(rf"^Ig@vds=({_NUM_RE})$", re.I), "Ig", "Vgs", "vds", 1),
    ("output", re.compile(rf"^id_vd@vgs=({_NUM_RE})$", re.I), "Id", "Vds", "vgs", 1),
    ("cv_vgs", re.compile(rf"^(cgs|cgd|cgg|cds)_vds({_NUM_RE})$", re.I), None, "Vgs", "vds", 2),
    ("cv_vds", re.compile(rf"^(cgs|cgd|cgg|cds)_vgs({_NUM_RE})$", re.I), None, "Vds", "vgs", 2),
]
_ROLE_S = re.compile(r"(^sp|;|freq)", re.I)
_ROLE_PULSE = re.compile(r"(time|pulse)", re.I)


def _monotone_ratio(pts) -> float:
    """相邻点单调不减（容忍 1e-12）的比例。"""
    if len(pts) < 2:
        return 1.0
    ok = sum(1 for i in range(len(pts) - 1)
             if float(pts[i + 1][1]) >= float(pts[i][1]) - 1e-12)
    return ok / (len(pts) - 1)


def detect_subth(pts) -> dict | None:
    """检测曲线的亚阈段（log10(y) 单调上升、SS 在 40–400 mV/dec 的连续区间）。

    返回 {"window":[x_lo,x_hi], "ss_mv_dec":…, "n_points":…, "levels":[y_lo,y_hi]}；
    没有合格段（全在强反型/全在底噪平台）返回 None。这是"页能力"的一部分：
    SS 模板直接用该窗口，模型不再猜电流目标。
    """
    p = sorted((float(x), float(y)) for x, y in pts if float(y) > 0)
    if len(p) < 2:
        return None
    logs = [(x, math.log10(y)) for x, y in p]
    runs, cur = [], []
    for i in range(len(logs) - 1):
        x1, l1 = logs[i]
        x2, l2 = logs[i + 1]
        if x2 == x1:
            continue
        s = (l2 - l1) / (x2 - x1)
        ss = 1000.0 / s if s > 0 else None
        if ss is not None and 40.0 <= ss <= 400.0:
            cur.append(i)
        else:
            if cur:
                runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    if not runs:
        return None
    best = max(runs, key=lambda r: logs[r[-1] + 1][1] - logs[r[0]][1])
    i0, i1 = best[0], best[-1] + 1
    slopes = [(logs[i + 1][1] - logs[i][1]) / (logs[i + 1][0] - logs[i][0])
              for i in best]
    mean_s = sum(slopes) / len(slopes)
    return {
        "window": [logs[i0][0], logs[i1][0]],
        "ss_mv_dec": round(1000.0 / mean_s, 1),
        "n_points": i1 - i0 + 1,
        "levels": [p[i0][1], p[i1][1]],
    }


def build_profiles(curves: dict, curve_pages: dict | None = None) -> dict:
    """curves: {name: [(x, y), ...]} → {name: profile}。"""
    pages = curve_pages or {}
    out: dict = {}
    for name, pts in (curves or {}).items():
        if not pts or len(pts) < 2:
            continue
        role, kind, axis, fixed, m = "other", None, None, {}, None
        for r, pat, k, ax, fk, fg in _RULES:
            m = pat.match(name)
            if m:
                role, kind, axis = r, k, ax
                fixed = {fk: float(m.group(fg))}
                break
        if m is None:
            if _ROLE_S.search(name):
                role, axis = "s", "freq"
            elif _ROLE_PULSE.search(name):
                role, axis = "pulse", "t"
        if role == "cv_vgs" and m is not None:
            kind = m.group(1).upper()
        if role == "cv_vds" and m is not None:
            kind = m.group(1).upper()
        xs = [float(x) for x, _ in pts]
        ys = [float(y) for _, y in pts]
        _sx = sorted(xs)
        _diffs = [(_sx[i + 1] - _sx[i]) for i in range(len(_sx) - 1)
                  if _sx[i + 1] - _sx[i] > 1e-12]
        _step = (sorted(_diffs)[len(_diffs) // 2] if _diffs else 0.0)
        subth = (detect_subth(pts)
                 if role in ("transfer", "ig", "output") else None)
        out[name] = {
            "curve": name,
            "page": pages.get(name) or name,
            "role": role, "kind": kind, "x": axis,
            "fixed": fixed,
            "n": len(pts),
            "x_range": (min(xs), max(xs)),
            "y_range": (min(ys), max(ys)),
            "y_max": max(ys),
            "monotone": round(_monotone_ratio(pts), 3),
            "step": round(_step, 6),
            "neg": sum(1 for y in ys if y < 0),
            "subth": subth,
        }
    return out


def _pick_low_high(cands: list, key: str, want) -> list:
    vals = [d["fixed"].get(key) for d in cands]
    if any(v is None for v in vals):
        return []
    w = str(want).strip().lower() if isinstance(want, str) else None
    if w in ("low", "min"):
        target = min(vals)
    elif w in ("high", "max"):
        target = max(vals)
    elif w in ("min_abs", "near_zero", "minabs"):
        target = min(vals, key=abs)
    elif w in ("max_abs",):
        target = max(vals, key=abs)
    else:
        try:
            target = float(want)
        except (TypeError, ValueError):
            return []
    return [d for d in cands
            if d["fixed"].get(key) is not None
            and abs(float(d["fixed"][key]) - target) <= 1e-9]


def resolve_curve(sel: dict, profiles: dict) -> str:
    """把模板的页选择器解析成具体曲线名。

    sel 例：{"role":"transfer","vd":"low"}
            {"role":"output","vg":2.5}
            {"role":"cv_vgs","kind":"CGS","vd":"high"}
            {"curve":"Id@vds=1"}              # 显式曲线名（兼容）
    """
    if not isinstance(sel, dict):
        raise ValueError(f"页选择器必须是对象（得到 {sel!r}）")
    if sel.get("curve"):
        name = str(sel["curve"])
        if name not in profiles:
            raise ValueError(f"曲线 {name!r} 不存在（可用：{sorted(profiles)[:8]}…）")
        return name
    role = sel.get("role")
    kind = sel.get("kind")
    cands = [d for d in profiles.values() if d["role"] == role]
    if kind:
        cands = [d for d in cands if (d["kind"] or "").upper() == str(kind).upper()]
    for sel_key, fixed_key in (("vd", "vds"), ("vds", "vds"),
                               ("vg", "vgs"), ("vgs", "vgs")):
        if sel_key in sel:
            cands = _pick_low_high(cands, fixed_key, sel[sel_key])
    if not cands:
        raise ValueError(f"没有匹配的资源：role={role} kind={kind} "
                         f"selector={ {k: v for k, v in sel.items() if k != 'role'} }")
    if len(cands) > 1:
        names = sorted(d["curve"] for d in cands)[:6]
        raise ValueError(f"页选择器不唯一（{len(cands)} 条：{names}…）；"
                         f"请补充 kind 或具体偏置")
    return cands[0]["curve"]


def _interp(pts, x: float) -> float:
    for i in range(len(pts) - 1):
        x1, y1 = float(pts[i][0]), float(pts[i][1])
        x2, y2 = float(pts[i + 1][0]), float(pts[i + 1][1])
        if x1 <= x <= x2:
            return y1 if x2 == x1 else y1 + (y2 - y1) * (x - x1) / (x2 - x1)
    return float(pts[-1][1]) if x > float(pts[-1][0]) else float(pts[0][1])


def frac_x(profile: dict, frac: float) -> float:
    """把 [0,1] 比例映射到该曲线的 x 范围。"""
    lo, hi = profile["x_range"]
    f = float(frac)
    if not (0.0 <= f <= 1.0):
        raise ValueError(f"x 比例必须在 [0,1]（得到 {f}）")
    return lo + f * (hi - lo)


def frac_y(profile: dict, frac: float) -> float:
    """按该曲线最大值的比例取目标 y（要求 y_max>0）。"""
    f = float(frac)
    if not (0.0 < f < 1.0):
        raise ValueError(f"y 比例必须在 (0,1)（得到 {f}）")
    ymax = float(profile["y_max"])
    if ymax <= 0:
        raise ValueError(f"曲线 {profile['curve']} 最大值为 {ymax}，无法按比例取目标")
    return f * ymax