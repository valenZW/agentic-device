# -*- coding: utf-8 -*-
"""网表公共部分（模型头、实例尺寸）。"""
from __future__ import annotations

from .card import model_lines


def model_head(be) -> tuple[list[str], float, float]:
    """.hdl + .model 参数 + .temp 行；返回 (lines, w, l)（w/l 单位米）。"""
    geo = getattr(be, "geo", {}) or {}
    t = float(geo.get("t", 25.0))
    w = float(geo.get("w") or getattr(be, "card_w", None) or 1e-3)
    l = float(geo.get("l") or getattr(be, "card_l", None) or 2.5e-7)
    lines = [f".hdl '{be.va_path.as_posix()}'"]
    lines += model_lines(be.model_name, be.params)
    lines.append(f".temp {t:g}")
    return lines, w, l


def device(instance: str, d: str, g: str, dt: str, model: str,
           w: float, l: float, nf: int = 1) -> str:
    return f"{instance} {d} {g} 0 0 {dt} {model} w={w:.10g} l={l:.10g} nf={nf}"