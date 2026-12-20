# -*- coding: utf-8 -*-
"""常用特征模板：把「结构 + 符号 + 单位」正确的表达式固化在代码里。

两种写法：
  1) 角色化（推荐）——模板只引用页的语义角色与该页量程的比例，代码解析：
       {"template": "ss_frac",
        "params": {"page": {"role": "transfer", "vd": "high"},
                   "frac_hi": 0.01, "frac_lo": 1e-4}}
  2) 绝对量（兼容旧计划）——直接给曲线名与绝对目标：
       {"template": "ss_log",
        "params": {"curve": "Id@vds=10", "i_hi": 1e-3, "i_lo": 1e-6}}

角色解析见 page_profiles.py；目标/量程的参考尺度取**数据侧**曲线（由
plan 节点 set_reference 注入），模型侧求值沿用同一目标，保证可比性。

模板展开时统一校验：曲线存在、目标在量程内、比例合法、亚阈段单调、
分母非零；不合法抛 ValueError，由 plan 求值校验显式报出。
"""
from __future__ import annotations

import math

from agentic_pkg.page_profiles import (build_profiles, frac_x, frac_y,
                                       resolve_curve)

TEMPLATES: dict[str, dict] = {}


def template(name: str, params: str, desc_zh: str, desc_en: str,
             legacy: bool = False):
    def deco(fn):
        TEMPLATES[name] = {"params": params, "desc_zh": desc_zh,
                           "desc_en": desc_en, "legacy": legacy,
                           "build": fn}
        return fn
    return deco


# ── 参考尺度：数据侧曲线与 profile（由 plan 节点注入）──────────
_REF = {"curves": None, "profiles": None}


def set_reference(curves: dict, curve_pages: dict | None = None) -> None:
    _REF["curves"] = dict(curves or {})
    _REF["profiles"] = build_profiles(curves or {}, curve_pages)


def get_reference() -> tuple[dict, dict]:
    """当前数据侧参考（curves, profiles）；未注入时返回空。"""
    return (_REF.get("curves") or {}, _REF.get("profiles") or {})


def _ref(curves):
    """数据侧参考：没有注入时退化为当前求值曲线（仅测试/独立调用）。"""
    rc = _REF["curves"]
    pr = _REF["profiles"]
    if rc is None or pr is None:
        pr = build_profiles(curves or {})
        rc = curves or {}
    return rc, pr


# ── 工具 ───────────────────────────────────────────────────────
def _curve_pts(curves, name):
    pts = (curves or {}).get(name)
    if not pts or len(pts) < 2:
        raise ValueError(f"曲线 {name!r} 不存在或点数不足")
    return pts


def _log(val, what):
    v = float(val)
    if v <= 0:
        raise ValueError(f"{what} 必须为正（得到 {v}）")
    return math.log10(v)


def _when_log(curve: str, target: float) -> dict:
    return {"op": "when", "curve": {"op": "log10", "curve": curve},
            "y": _log(target, "目标电流")}


def _cross_log_x(pts, target: float) -> float:
    """在 log10(y) 上找 y=target 的 x（严格：不可达就报错）。"""
    logs = [(float(x), math.log10(max(float(y), 1e-30))) for x, y in pts]
    t = math.log10(target)
    for i in range(len(logs) - 1):
        (x1, y1), (x2, y2) = logs[i], logs[i + 1]
        if (y1 - t) * (y2 - t) <= 0 and y1 != y2:
            return x1 + (x2 - x1) * (t - y1) / (y2 - y1)
    raise ValueError(f"目标 {target:g} 不可达（对数段 y 范围 "
                     f"[{10 ** logs[0][1]:g}, {10 ** logs[-1][1]:g}]）")


def _check_segment_monotone(pts, x_lo: float, x_hi: float,
                            y_lo: float, y_hi: float) -> None:
    """两级之间的数据点必须落在 [y_lo, y_hi] 的单调上升通道里。

    采样稀疏时（区间内 0–1 个点）仍允许计算——两个交点来自相邻线段，
    其内部本身单调；只对区间内的观测点做通道检查。
    """
    lo_l, hi_l = math.log10(max(y_lo, 1e-30)), math.log10(max(y_hi, 1e-30))
    seg = sorted((float(x), float(y)) for x, y in pts
                 if min(x_lo, x_hi) < float(x) < max(x_lo, x_hi))
    prev = lo_l
    for _, y in seg + [(0.0, y_hi)]:
        cur = math.log10(max(y, 1e-30))
        if cur < prev - 0.05:          # 允许 0.05 decade 的数值噪声
            raise ValueError(
                f"亚阈段非单调（区间内有点回落到 {y:g}，低于上一级），"
                f"不能用两级电流差计算 SS")
        prev = max(prev, cur)


def _resolve(params: dict, profiles):
    if "page" not in params:
        raise ValueError("缺少 page 选择器（角色化模板必须给 page）")
    return resolve_curve(params["page"], profiles)


def _prof(profiles, curve):
    return profiles.get(curve) or {}


@template("value_at_frac", "{page, x_frac∈[0,1]}",
          "页内某位置的值（y 轴）", "Value (y) at a position within the page")
def _value_at_frac(p: dict, curves, profiles):
    c = _resolve(p, profiles)
    prof = _prof(profiles, c)
    return {"op": "find_at", "curve": c, "x": frac_x(prof, p["x_frac"])}


@template("bias_at_frac", "{page, x_frac∈[0,1]}",
          "页内某位置的偏置（x 轴）", "Bias (x) at a position within the page")
def _bias_at_frac(p: dict, curves, profiles):
    c = _resolve(p, profiles)
    prof = _prof(profiles, c)
    return {"op": "const", "value": frac_x(prof, p["x_frac"])}


def _ratio_expr(curve: str, x_num: float, x_den: float) -> dict:
    return {"op": "div",
            "a": {"op": "find_at", "curve": curve, "x": x_num},
            "b": {"op": "find_at", "curve": curve, "x": x_den}}


# ── 角色化模板（推荐）─────────────────────────────────────────
@template("vth_frac", "{page, frac∈(0,1)}",
          "恒流阈值：目标 = frac × 该页最大值，返回 Vgs",
          "Constant-current threshold: target = frac * page max -> Vgs")
def _vth_frac(p: dict, curves, profiles):
    c = _resolve(p, profiles)
    prof = _prof(profiles, c)
    return _when_log(c, frac_y(prof, p["frac"]))


@template("ss_window", "{page, window?=页能力表亚阈窗}",
          "亚阈摆幅（V/dec）：窗口端点的 log10 斜率倒数（窗口由页能力表给出）",
          "Subthreshold swing (V/dec): inverse of the endpoint log10 slope within the detected window")
def _ss_window(p: dict, curves, profiles):
    c = _resolve(p, profiles)
    prof = _prof(profiles, c)
    sub = prof.get("subth")
    if not sub:
        raise ValueError(f"曲线 {c} 无可用亚阈段"
                         f"（没有 40–400 mV/dec 的对数线性段）")
    win = p.get("window") or sub["window"]
    if not (isinstance(win, (list, tuple)) and len(win) == 2):
        raise ValueError("window 必须是 [lo, hi]")
    lo, hi = float(win[0]), float(win[1])
    s0, s1 = sub["window"]
    x0, x1 = prof["x_range"]
    if not (x0 <= lo < hi <= x1):
        raise ValueError(f"window [{lo:g},{hi:g}] 超出曲线范围 [{x0:g},{x1:g}]")
    if lo < s0 - 1e-9 or hi > s1 + 1e-9:
        raise ValueError(f"window [{lo:g},{hi:g}] 超出该页检测到的亚阈段 "
                         f"[{s0:g},{s1:g}]（亚阈 {sub['ss_mv_dec']:g} mV/dec）")
    # SS = (x_hi − x_lo) / (log10 I(x_hi) − log10 I(x_lo))
    return {"op": "div", "a": hi - lo,
            "b": {"op": "sub",
                  "a": {"op": "log10",
                        "a": {"op": "find_at", "curve": c, "x": hi}},
                  "b": {"op": "log10",
                        "a": {"op": "find_at", "curve": c, "x": lo}}}}


@template("ss_frac", "{page, frac_hi>frac_lo, both∈(0,1)}",
          "亚阈摆幅（V/dec）：两级电流 = frac × 该页最大值；要求段内单调",
          "Subthreshold swing (V/dec): levels = frac * page max; segment must be monotone",
          legacy=True)
def _ss_frac(p: dict, curves, profiles):
    c = _resolve(p, profiles)
    prof = _prof(profiles, c)
    hi = frac_y(prof, p["frac_hi"])
    lo = frac_y(prof, p["frac_lo"])
    if hi <= lo:
        raise ValueError(f"ss_frac 要求 frac_hi > frac_lo（得到 {hi:g} ≤ {lo:g}）")
    ref, _ = _ref(curves)
    pts = _curve_pts(ref, c)
    x_lo = _cross_log_x(pts, lo)
    x_hi = _cross_log_x(pts, hi)
    _check_segment_monotone(pts, x_lo, x_hi, lo, hi)
    return {"op": "div",
            "a": {"op": "sub", "a": _when_log(c, hi), "b": _when_log(c, lo)},
            "b": math.log10(hi / lo)}


@template("dibl_frac", "{page_low, page_high, frac∈(0,1)}",
          "DIBL：两页各自按 frac 取恒流阈值后相减（Vth低−Vth高）",
          "DIBL: per-page threshold at the same frac, low-Vds minus high-Vds")
def _dibl_frac(p: dict, curves, profiles):
    cl = _resolve({**p, "page": p["page_low"]}, profiles)
    ch = _resolve({**p, "page": p["page_high"]}, profiles)
    pl, ph = _prof(profiles, cl), _prof(profiles, ch)
    tl = frac_y(pl, p["frac"])
    th = frac_y(ph, p["frac"])
    return {"op": "sub", "a": _when_log(cl, tl), "b": _when_log(ch, th)}


@template("rollback_frac", "{page, x_peak_frac, x_end_frac∈[0,1]}",
          "回落比：(I(x_peak)−I(x_end))/I(x_peak)，x 按页 x 范围的比例取",
          "Rollback ratio: (I(x_peak)-I(x_end))/I(x_peak), x as fractions of page x-range")
def _rollback_frac(p: dict, curves, profiles):
    c = _resolve(p, profiles)
    prof = _prof(profiles, c)
    xp = frac_x(prof, p["x_peak_frac"])
    xe = frac_x(prof, p["x_end_frac"])
    ref, _ = _ref(curves)
    pts = _curve_pts(ref, c)
    from agentic_pkg.page_profiles import _interp
    if _interp(pts, xp) == 0:
        raise ValueError(f"曲线 {c} 在 x={xp:g} 处为 0，无法作分母")
    return {"op": "div",
            "a": {"op": "sub",
                  "a": {"op": "find_at", "curve": c, "x": xp},
                  "b": {"op": "find_at", "curve": c, "x": xe}},
            "b": {"op": "find_at", "curve": c, "x": xp}}


@template("ratio_frac", "{page, x_num_frac, x_den_frac∈[0,1]}",
          "两点比值：I(x_num)/I(x_den)，x 按页 x 范围的比例取",
          "Ratio at two x positions: I(x_num)/I(x_den), x as fractions of page x-range")
def _ratio_frac(p: dict, curves, profiles):
    c = _resolve(p, profiles)
    prof = _prof(profiles, c)
    xn = frac_x(prof, p["x_num_frac"])
    xd = frac_x(prof, p["x_den_frac"])
    ref, _ = _ref(curves)
    pts = _curve_pts(ref, c)
    from agentic_pkg.page_profiles import _interp
    if _interp(pts, xd) == 0:
        raise ValueError(f"曲线 {c} 在 x={xd:g} 处为 0，无法作分母")
    return _ratio_expr(c, xn, xd)


@template("slope_at_frac", "{page, x_frac∈[0,1]}",
          "某点的一阶导数（曲线变换 deriv 的正确用法），x 按页范围比例取",
          "First derivative at a position (correct use of deriv), x as a fraction of page x-range")
def _slope_at_frac(p: dict, curves, profiles):
    c = _resolve(p, profiles)
    prof = _prof(profiles, c)
    x = frac_x(prof, p["x_frac"])
    return {"op": "find_at", "curve": {"op": "deriv", "curve": c}, "x": x}


# ── 绝对量模板（兼容；新计划优先用上面的 frac 版本）────────────
@template("vth_cc", "{curve, id_target>0}", "恒流阈值（绝对电流）",
          "Constant-current threshold (absolute current)", legacy=True)
def _vth_cc(p: dict, curves, profiles):
    c = str(p["curve"])
    _curve_pts(_ref(curves)[0], c)
    t = float(p["id_target"])
    return _when_log(c, t)


@template("ss_log", "{curve, i_hi>i_lo>0}", "亚阈摆幅（绝对两级电流）",
          "Subthreshold swing (absolute two current levels)", legacy=True)
def _ss_log(p: dict, curves, profiles):
    c = str(p["curve"])
    hi, lo = float(p["i_hi"]), float(p["i_lo"])
    if hi <= lo:
        raise ValueError(f"ss_log 要求 i_hi > i_lo（得到 {hi:g} ≤ {lo:g}）")
    _curve_pts(_ref(curves)[0], c)
    return {"op": "div",
            "a": {"op": "sub", "a": _when_log(c, hi), "b": _when_log(c, lo)},
            "b": math.log10(hi / lo)}


@template("dibl_shift", "{curve_low, curve_high, id_target>0}",
          "DIBL（绝对电流）", "DIBL (absolute current)", legacy=True)
def _dibl_shift(p: dict, curves, profiles):
    cl, ch = str(p["curve_low"]), str(p["curve_high"])
    t = float(p["id_target"])
    _curve_pts(_ref(curves)[0], cl)
    _curve_pts(_ref(curves)[0], ch)
    return {"op": "sub", "a": _when_log(cl, t), "b": _when_log(ch, t)}


@template("rollback_ratio", "{curve, x_peak, x_end}", "回落比（绝对 x）",
          "Rollback ratio (absolute x)", legacy=True)
def _rollback_ratio(p: dict, curves, profiles):
    c = str(p["curve"])
    xp, xe = float(p["x_peak"]), float(p["x_end"])
    ref, _ = _ref(curves)
    pts = _curve_pts(ref, c)
    from agentic_pkg.page_profiles import _interp
    if _interp(pts, xp) == 0:
        raise ValueError(f"曲线 {c} 在 x={xp:g} 处为 0，无法作分母")
    return {"op": "div",
            "a": {"op": "sub",
                  "a": {"op": "find_at", "curve": c, "x": xp},
                  "b": {"op": "find_at", "curve": c, "x": xe}},
            "b": {"op": "find_at", "curve": c, "x": xp}}


@template("ratio_at", "{curve, x_num, x_den}", "两点比值（绝对 x）",
          "Ratio at two absolute x positions", legacy=True)
def _ratio_at(p: dict, curves, profiles):
    c = str(p["curve"])
    xn, xd = float(p["x_num"]), float(p["x_den"])
    ref, _ = _ref(curves)
    pts = _curve_pts(ref, c)
    from agentic_pkg.page_profiles import _interp
    if _interp(pts, xd) == 0:
        raise ValueError(f"曲线 {c} 在 x={xd:g} 处为 0，无法作分母")
    return _ratio_expr(c, xn, xd)


# ── 结构化 spec → 模板参数（固定字段，不允许动态键）───────────────
_BIAS_ALIASES = {"vd": "vd", "vds": "vd", "vg": "vg", "vgs": "vg"}
_PAGE_TEMPLATES = {"vth_frac", "ss_window", "ss_frac", "rollback_frac",
                   "ratio_frac", "slope_at_frac",
                   "value_at_frac", "bias_at_frac"}
_FRAC_KEYS = ("frac", "frac_hi", "frac_lo", "x_peak_frac", "x_end_frac",
              "x_num_frac", "x_den_frac", "x_frac")


def _spec_selector(page) -> dict:
    """结构化页选择器：{"role","bias","pick","value"} → resolve_curve 的 selector。"""
    if not isinstance(page, dict):
        raise ValueError("page 选择器必须是对象 {role, bias, pick, value}")
    role = page.get("role")
    if not role:
        raise ValueError("page.role 缺失（transfer/output/ig/cv_vgs/cv_vds/s/pulse）")
    sel = {"role": str(role)}
    bias_raw = page.get("bias")
    if bias_raw:
        bias = _BIAS_ALIASES.get(str(bias_raw).strip().lower())
        if bias is None:
            raise ValueError(f"page.bias 必须是 vd 或 vg（得到 {bias_raw!r}）")
        pick = page.get("pick")
        if pick in ("low", "high", "min_abs", "max_abs"):
            sel[bias] = pick
        elif pick == "value":
            val = page.get("value")
            if not isinstance(val, (int, float)):
                raise ValueError("page.pick=value 时 page.value 必须是数值")
            sel[bias] = float(val)
        else:
            raise ValueError(f"page.pick 必须是 low/high/min_abs/max_abs/value"
                             f"（得到 {pick!r}）")
    return sel


def spec_params(feature: dict) -> dict:
    """把结构化 feature spec 转成模板 build() 的 params。"""
    t = feature.get("template")
    p: dict = {}
    if t == "dibl_frac":
        p["page_low"] = _spec_selector(feature.get("page_low"))
        p["page_high"] = _spec_selector(feature.get("page_high"))
    elif t in _PAGE_TEMPLATES:
        p["page"] = _spec_selector(feature.get("page"))
    else:
        raise ValueError(f"未知特征模板 {t!r}（可用：{sorted(TEMPLATES)}）")
    for k in _FRAC_KEYS:
        if k in feature:
            try:
                p[k] = float(feature[k])
            except (TypeError, ValueError):
                raise ValueError(f"{k} 必须是数值（得到 {feature[k]!r}）")
    if "window" in feature:
        win = feature["window"]
        if not (isinstance(win, (list, tuple)) and len(win) == 2):
            raise ValueError("window 必须是 [lo, hi]")
        p["window"] = [float(win[0]), float(win[1])]
    return p


def feature_expr(feature: dict):
    """feature 条目 → 可求值表达式。

    - template=内置模板：由 spec 固定字段生成模板调用；
    - template="custom"：必须给 expr（自由 DSL，严格语义）；
    - 旧格式（只有 expr）：按 legacy 处理。
    """
    if not isinstance(feature, dict):
        raise ValueError(f"feature 条目必须是对象（得到 {feature!r}）")
    t = feature.get("template")
    if t == "custom":
        e = feature.get("expr")
        if not isinstance(e, dict):
            raise ValueError('template="custom" 时必须提供 expr（对象）')
        return e
    if t:
        return {"template": t, "params": spec_params(feature)}
    e = feature.get("expr")
    if not isinstance(e, dict):
        raise ValueError("feature 缺少 template（推荐）或 expr（legacy）")
    return e


# ── 展开与文档 ─────────────────────────────────────────────────
def expand_feature_expr(expr, curves=None, _depth: int = 0):
    """把表达式树里的模板节点展开成 DSL；角色选择器按数据 profile 解析。"""
    if _depth > 30:
        raise ValueError("特征模板嵌套过深")
    if isinstance(expr, dict):
        if "template" in expr:
            name = str(expr.get("template"))
            spec = TEMPLATES.get(name)
            if spec is None:
                raise ValueError(f"未知特征模板 {name!r}（可用：{sorted(TEMPLATES)}）")
            params = expr.get("params") or {}
            if not isinstance(params, dict):
                raise ValueError(f"模板 {name} 的 params 必须是对象")
            _, profiles = _ref(curves)
            return expand_feature_expr(spec["build"](params, curves, profiles),
                                       curves, _depth + 1)
        return {k: expand_feature_expr(v, curves, _depth + 1)
                for k, v in expr.items()}
    if isinstance(expr, list):
        return [expand_feature_expr(v, curves, _depth + 1) for v in expr]
    return expr


def profiles_table(max_rows: int = 80) -> str:
    """页能力表（代码计算）：给 plan 提示词用的紧凑文本。"""
    prof = (_REF.get("profiles") or {})
    if not prof:
        return "（暂无页能力信息）"
    lines = []
    for d in sorted(prof.values(), key=lambda d: (str(d.get("role")),
                                                  str(d.get("fixed")),
                                                  d["curve"]))[:max_rows]:
        s = (f"  {d['curve']:<22} role={str(d.get('role')):<8} "
             f"x={str(d.get('x') or '?'):<4} fixed={d.get('fixed')} "
             f"n={d['n']} step={d.get('step', 0):g} "
             f"x[{d['x_range'][0]:g},{d['x_range'][1]:g}] "
             f"y[{d['y_range'][0]:g},{d['y_range'][1]:g}] "
             f"mono={d.get('monotone')} neg={d.get('neg', 0)}")
        sub = d.get("subth")
        if sub:
            s += (f" subth={sub['ss_mv_dec']:g}mV/dec "
                  f"win={sub['window']} n={sub['n_points']}")
        else:
            s += " subth=none"
        lines.append(s)
    if len(prof) > max_rows:
        lines.append(f"  …（共 {len(prof)} 条曲线，已截断）")
    return "\n".join(lines)


def templates_doc(lang: str = "zh") -> str:
    """由注册表生成提示词里的模板清单（避免手写清单漂移）。"""
    lines = []
    for name, spec in TEMPLATES.items():
        if spec.get("legacy"):
            continue
        if str(lang).lower() == "en":
            lines.append(f"  - {name:15s} {spec['params']:26s} {spec['desc_en']}")
        else:
            lines.append(f"  - {name:15s} {spec['params']:26s} {spec['desc_zh']}")
    return "\n".join(lines)