# -*- coding: utf-8 -*-
"""校验 ASM-HEMT 模型卡参数是否在 va 源码声明的范围内。

背景（2026-11-06）：D-mode 质量卡的 `vsat=-0.35` 越界（va:388 要求 ≥1e3），
NanoSpice 直接 FATAL：
    PMI: ERROR:Out of range from [1000:1.79769e+308): real parameter vsat = -3.5e-01
→ 仿真无结果、视图误差恒 NaN、合成脚本 240s 超时。越界参数卡不会在
LoadModel/AddModelSource 阶段报错，只会在实际仿真时静默失败，必须前置校验。

用法：
  .venv/Scripts/python.exe tools/check_card_ranges.py <card.lib> [...]
  .venv/Scripts/python.exe tools/check_card_ranges.py --va refs/asm-hemt/vacode/asmhemt.va card1 card2
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_VA = ROOT / "tools" / "vendor" / "asmhemt.va"
DEF_RE = re.compile(
    r"`MP(?:Rco|Roo|Isw|Icc)\(\s*([A-Za-z_][\w]*)\s*,"   # 名字
    r"([^,]*)\s*,[^,]*,\s*([^,]*)\s*,\s*([^,]*)\s*,")   # def, unit, lwr, upr


def parse_vars(va: pathlib.Path) -> dict[str, tuple[float, float]]:
    """参数名 → (lwr, upr)。inf/-inf 交给 float()。"""
    out = {}
    for line in va.read_text(errors="ignore").splitlines():
        m = DEF_RE.search(line)
        if not m:
            continue
        name, lwr, upr = m.group(1), m.group(3), m.group(4)

        def num(s):
            s = s.strip().replace("`", "")
            return float(s) if s not in ("", "inf", "-inf") else (
                float("inf") if s == "inf" else float("-inf"))
        try:
            out[name] = (num(lwr), num(upr))
        except ValueError:
            pass
    return out


def parse_card(card: pathlib.Path) -> dict[str, float]:
    """解析 .model 语句（跨行 + 续行），返回 name → value。"""
    vals = {}
    joined = []
    for line in card.read_text(errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("+") and joined:
            joined[-1] += " " + s[1:]
        elif s.startswith(".model") or s.startswith(".MODEL"):
            joined.append(s)
    for stmt in joined:
        for m in re.finditer(r"([A-Za-z_][\w]*)\s*=\s*([-+0-9.eE]+)", stmt):
            try:
                vals[m.group(1)] = float(m.group(2))
            except ValueError:
                pass
    return vals


def check(card: pathlib.Path, var_range: dict) -> int:
    vals = parse_card(card)
    if not vals:
        print(f"  ⚠️ {card.name}: 未解析到 .model 参数")
        return 1
    bad = []
    for name, v in vals.items():
        rng = var_range.get(name)
        if not rng:
            continue
        lo, hi = rng
        if not (lo <= v < hi):
            bad.append((name, v, lo, hi))
    print(f"{card}：{len(vals)} 个参数，越界 {len(bad)} 个")
    for name, v, lo, hi in bad:
        print(f"  ✗ {name} = {v:g}  越界（要求 [{lo:g}, {hi:g})）")
    return len(bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--va", default=str(DEFAULT_VA))
    ap.add_argument("cards", nargs="+")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    vr = parse_vars(pathlib.Path(a.va))
    print(f"va 参数定义：{len(vr)} 个（{a.va}）")
    total = 0
    for c in a.cards:
        total += check(pathlib.Path(c), vr)
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
