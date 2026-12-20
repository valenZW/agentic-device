# -*- coding: utf-8 -*-
"""测量代数：模板原子 + 带量纲的浅层标量组合。

feat 节点两种形态：
  · 原子：{"template": "<名字>", "page": {...}, "frac"/"window"/...}
  · 组合：{"op": "add|sub|mul|div|abs|neg|log10|lt|le|gt|ge|eq|const",
           "a": <节点>, "b": <节点>}   （const 用 {"op":"const","value":N}）

组合只作用于原子/子组合（深度 ≤ MAX_DEPTH），不做曲线级自由 AST；
每个原子带符号量纲（V、V/dec、Id、Id/V、无量纲…），
add/sub/比较要求同量纲，mul/div 合并量纲，log10 只接受无量纲正值。
"""
from __future__ import annotations

import math

from agentic_pkg.feature_templates import (TEMPLATES, get_reference,
                                           spec_params)
from agentic_pkg.page_profiles import resolve_curve

MAX_DEPTH = 3


def _u(**kw) -> tuple:
    return tuple(sorted((k, int(v)) for k, v in kw.items() if v))


def _mul(u1: tuple, u2: tuple) -> tuple:
    d = {}
    for k, v in u1:
        d[k] = d.get(k, 0) + v
    for k, v in u2:
        d[k] = d.get(k, 0) + v
    return tuple(sorted((k, v) for k, v in d.items() if v))


def _div(u1: tuple, u2: tuple) -> tuple:
    d = {}
    for k, v in u1:
        d[k] = d.get(k, 0) + v
    for k, v in u2:
        d[k] = d.get(k, 0) - v
    return tuple(sorted((k, v) for k, v in d.items() if v))


def _ustr(u: tuple) -> str:
    if not u:
        return "无量纲"
    num = [k if v == 1 else f"{k}^{v}" for k, v in u if v > 0]
    den = [k if v == -1 else f"{k}^{-v}" for k, v in u if v < 0]
    s = "·".join(num) or "1"
    if den:
        s += "/" + "·".join(den)
    return s


def _xunit(axis) -> str:
    return {"Vgs": "V", "Vds": "V", "freq": "Hz", "t": "s"}.get(
        str(axis), str(axis or "x"))


def _atom_unit(t: str, node: dict, profiles: dict) -> tuple:
    """原子模板的返回量纲。"""
    if t in ("vth_frac", "vth_cc", "dibl_frac", "dibl_shift"):
        return _u(V=1)
    if t in ("ss_window", "ss_frac", "ss_log"):
        return _u(V=1, dec=-1)
    if t in ("rollback_frac", "ratio_frac", "rollback_ratio", "ratio_at"):
        return ()
    page = node.get("page")
    if t in ("slope_at_frac", "value_at_frac", "bias_at_frac"):
        if not isinstance(page, dict):
            raise ValueError(f"{t} 需要 page 选择器")
        c = resolve_curve(page, profiles)
        prof = profiles.get(c) or {}
        kind = str(prof.get("kind") or "y")
        xu = _xunit(prof.get("x"))
        if t == "slope_at_frac":
            return _u(**{kind: 1, xu: -1})
        if t == "value_at_frac":
            return _u(**{kind: 1})
        return _u(**{xu: 1})                       # bias_at_frac
    return ()


def evaluate_feature(feature: dict, curves=None) -> float:
    """求值一个 feature（原子/组合/legacy expr），返回标量。"""
    from agentic_pkg.core import feature_eval
    _, profiles = get_reference()

    def node_val(n, depth: int):
        if depth > MAX_DEPTH:
            raise ValueError(f"测量组合深度超过 {MAX_DEPTH}")
        if not isinstance(n, dict):
            raise ValueError(f"measure 节点必须是对象（得到 {n!r}）")
        t = n.get("template")
        if t and t != "custom":
            if t not in TEMPLATES:
                raise ValueError(f"未知特征模板 {t!r}")
            expr = {"template": t, "params": spec_params(n)}
            v = float(feature_eval(expr, curves, {}))
            return v, _atom_unit(t, n, profiles)
        op = n.get("op")
        if op == "const":
            return float(n.get("value")), ()
        if op in ("abs", "neg"):
            v, u = node_val(n.get("a"), depth + 1)
            return (abs(v) if op == "abs" else -v), u
        if op == "log10":
            v, u = node_val(n.get("a"), depth + 1)
            if u:
                raise ValueError(f"log10 需要无量纲输入（得到 {_ustr(u)}）")
            if v <= 0:
                raise ValueError(f"log10 输入必须为正（得到 {v:g}）")
            return math.log10(v), ()
        if op in ("add", "sub", "mul", "div",
                  "lt", "le", "gt", "ge", "eq"):
            va, ua = node_val(n.get("a"), depth + 1)
            vb, ub = node_val(n.get("b"), depth + 1)
            if op in ("add", "sub", "lt", "le", "gt", "ge", "eq") and ua != ub:
                raise ValueError(f"{op} 需要相同量纲"
                                 f"（{_ustr(ua)} vs {_ustr(ub)}）")
            if op == "add":
                return va + vb, ua
            if op == "sub":
                return va - vb, ua
            if op == "mul":
                return va * vb, _mul(ua, ub)
            if op == "div":
                if vb == 0:
                    raise ValueError("除以 0")
                return va / vb, _div(ua, ub)
            res = {"lt": va < vb, "le": va <= vb, "gt": va > vb,
                   "ge": va >= vb, "eq": abs(va - vb) < 1e-12}[op]
            return (1.0 if res else 0.0), ()
        if n.get("expr") is not None and not t:
            return float(feature_eval(n["expr"], curves, {})), ()
        if op is None and t is None and n.get("expr") is None:
            raise ValueError("feature 需要 expr（自由 DSL）或 template（快捷模板）")
        raise ValueError(f"未知 measure 节点（op={op!r}, template={t!r}）")

    return node_val(feature, 0)[0]