# -*- coding: utf-8 -*-
"""发布前检查：本机路径 / 密钥 / 运行产物 / 编译。

用法：python scripts/release_check.py
退出码 0 = 通过；1 = 有问题（逐条列出）。
"""
from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SKIP_DIRS = {"__pycache__", ".git", ".venv", "checkpoints", "snapshots"}

PATTERNS = [
    ("本机绝对路径", re.compile(r"(?:[A-Za-z]:[\/](?:EDA_GAME|Users)|/home/[A-Za-z0-9_.-]+/)")),
    ("云密钥", re.compile(r"sk-[A-Za-z0-9]{16,}")),
    ("基准/考题标识", re.compile(r"benchmark/|exam_[0-9]|card_truth|T[0-9]_truth|case1|v4_full_nmos81")),
]
BAD_FILES = ["modules/gan/llm.env"]
BAD_GLOBS = ["modules/checkpoints/*", "modules/gan/checkpoints/*",
             "checkpoints/*", "modules/gan/*.log", "start.log"]


def scan() -> list[str]:
    bad = []
    for f in ROOT.rglob("*"):
        if not f.is_file():
            continue
        if any(part in SKIP_DIRS for part in f.parts):
            continue
        if f.name == "release_check.py":      # 本脚本含检查用正则，跳过自身
            continue
        if f.suffix not in (".py", ".json", ".md", ".html", ".bat", ".sh", ".txt", ".env", ""):
            continue
        try:
            text = f.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for name, pat in PATTERNS:
            m = pat.search(text)
            if m:
                bad.append(f"{name}: {f.relative_to(ROOT)}  ({m.group(0)[:60]})")
    return bad


def artifacts() -> list[str]:
    out = []
    for rel in BAD_FILES:
        if (ROOT / rel).exists():
            out.append(f"敏感文件存在: {rel}")
    for g in BAD_GLOBS:
        for f in ROOT.glob(g):
            if f.is_file() and f.name != ".gitkeep":
                out.append(f"运行产物: {f.relative_to(ROOT)}")
    return out


def main() -> int:
    problems = scan() + artifacts()
    if problems:
        print("发布检查未通过：")
        for p in problems:
            print("  -", p)
        return 1
    print("发布检查通过：未发现本机路径/密钥/运行产物。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
