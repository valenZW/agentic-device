# -*- coding: utf-8 -*-
"""HSPICE 输出解析：SI 后缀数值、DC 输出表、AC 输出表。"""
from __future__ import annotations

import re

# HSPICE 数值后缀。注意频率列用 `x` 表示 ×1e6（1 MHz 打印为 1.00000x）。
_SCALE = {"t": 1e12, "g": 1e9, "meg": 1e6, "k": 1e3, "m": 1e-3,
          "u": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15, "a": 1e-18, "x": 1e6}
_NUM_RE = re.compile(
    r"^([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
    r"(meg|t|g|k|u|n|p|f|a|x|m)?$")


def spice_num(tok: str) -> float:
    """`500.0000m` → 0.5；`-1.0833` → -1.0833；无法解析抛 ValueError。"""
    m = _NUM_RE.match(tok.strip())
    if not m:
        raise ValueError(tok)
    v = float(m.group(1))
    suf = m.group(2)
    return v * (_SCALE[suf] if suf else 1.0)


# ── DC 输出表 ────────────────────────────────────────────────────
# 外层扫描分段标记：`*** parameter 0:vg  =   500.0000m ***`
_PARAM_RE = re.compile(r"\*\*\*\s*parameter\s+0:(\w+)\s*=\s*(\S+)\s*\*\*\*")


def parse_dc_tables(text: str) -> list[dict]:
    """DC 输出 → [{"outer": "vg", "value": 0.5, "rows": [(inner, current)]}]。

    表格结构（V-2023 实测）：
        *** parameter 0:vg = 0.5 ***
        x
         volt  current
               vd
         0.    0.
         1.    -226.6m
        y
    表头两行在数值解析阶段自然失败被跳过。
    """
    segs: list[dict] = []
    cur = None
    in_table = False
    for line in text.splitlines():
        m = _PARAM_RE.search(line)
        if m:
            try:
                val = spice_num(m.group(2))
            except ValueError:
                val = float("nan")
            cur = {"outer": m.group(1).lower(), "value": val, "rows": []}
            segs.append(cur)
            in_table = False
            continue
        s = line.strip()
        if s == "x":
            in_table = True
            continue
        if s == "y":
            in_table = False
            continue
        if in_table and cur is not None:
            toks = s.split()
            if len(toks) == 2:
                try:
                    cur["rows"].append((spice_num(toks[0]), spice_num(toks[1])))
                except ValueError:
                    continue
    return segs


# ── AC 输出表 ────────────────────────────────────────────────────
def parse_ac_blocks(text: str, ncols: int) -> list[list[tuple]]:
    """AC 输出 → 每个 `x…y` 表块一行数值列表。

    V-2023 实测：`.print ac` 的多组变量被拆成**每个变量组一个表块**，
    每块每行 = freq + ncols 个数值（如 im/ip 成对 → ncols=4）。
    单频点块 1 行；频率扫描块多行。
    """
    blocks: list[list[tuple]] = []
    cur: list[tuple] | None = None
    in_tab = False
    for ln in text.splitlines():
        s = ln.strip()
        if s == "x":
            in_tab = True
            cur = []
            continue
        if s == "y":
            in_tab = False
            if cur is not None:
                blocks.append(cur)
            cur = None
            continue
        if in_tab and cur is not None:
            toks = s.split()
            if len(toks) == 1 + ncols:
                try:
                    cur.append(tuple(spice_num(t) for t in toks))
                except ValueError:
                    continue
    return blocks