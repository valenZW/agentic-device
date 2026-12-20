# -*- coding: utf-8 -*-
"""文档双语：把中文 Markdown 自动翻译成英文版（*.en.md）。

README 特殊处理：生成英文主入口 README.md，中文原文保存为 README.zh-CN.md，
两者顶部加语言切换链接。其它文档保持中文原路径，另生成同目录 *.en.md。

用法：
  python tools/i18n_build_docs.py            # 翻译全部
  python tools/i18n_build_docs.py --only README.md docs/ARCHITECTURE.md
生成结果请人工审校（表格与代码块尤其）。
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
MOD = ROOT / "modules" / "gan"
sys.path.insert(0, str(MOD))

POLICY = """Translate the following Chinese Markdown document into English.

Rules:
- Preserve ALL Markdown structure exactly: headings, bullet lists, numbered lists,
  tables (keep the same columns/rows and alignment), code blocks (do not translate
  code), links (keep URLs), images, horizontal rules.
- Keep identifiers, file paths, commands, environment variables, parameter names,
  JSON keys and numbers unchanged.
- Translate prose faithfully and completely; professional technical English.
- Do not add or remove sections; do not add commentary.
- Output ONLY the translated Markdown document.
"""

JOBS = [
    ("docs/ARCHITECTURE.md", "docs/ARCHITECTURE.en.md"),
    ("docs/DATA-FORMAT.md", "docs/DATA-FORMAT.en.md"),
    ("docs/CV-S-BACKEND.md", "docs/CV-S-BACKEND.en.md"),
    ("modules/gan/README.md", "modules/gan/README.en.md"),
    ("modules/gan/webui/README.md", "modules/gan/webui/README.en.md"),
    ("tools/README.md", "tools/README.en.md"),
]


def make_llm():
    from agentic_pkg.config import _load_env_file
    _load_env_file(str(MOD / "llm.env"))
    from langchain_anthropic import ChatAnthropic
    return ChatAnthropic(
        model=os.environ.get("AGENTIC_GAN_LLM_MODEL") or "deepseek-flash",
        base_url=os.environ.get("AGENTIC_GAN_LLM_BASE_URL"),
        api_key=os.environ.get("AGENTIC_GAN_LLM_API_KEY"),
        max_tokens=32768, thinking={"type": "disabled"}, timeout=600)


def translate(llm, text: str) -> str:
    r = llm.invoke([{"role": "user", "content": POLICY + "\n\n--- 原文 ---\n" + text}])
    out = r.content if isinstance(r.content, str) else "".join(
        b.get("text", "") for b in r.content if isinstance(b, dict))
    out = out.strip()
    if out.startswith("```"):
        out = "\n".join(out.splitlines()[1:])
    if out.endswith("```"):
        out = "\n".join(out.splitlines()[:-1])
    return out.strip() + "\n"


def link_line_en(zh_name: str) -> str:
    return f"> English | [中文（简体）]({zh_name})\n\n"


def link_line_zh(en_name: str) -> str:
    return f"> [English]({en_name}) | 中文（简体）\n\n"


def add_top_link(path: pathlib.Path, line: str) -> None:
    s = path.read_text(encoding="utf-8")
    if line.strip() in s:
        return
    lines = s.splitlines(keepends=True)
    # 在第一个标题行之后插入
    for i, l in enumerate(lines):
        if l.startswith("# "):
            lines.insert(i + 1, "\n" + line)
            break
    else:
        lines = [line] + lines
    path.write_text("".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()

    llm = make_llm()
    todo = [j for j in JOBS if not a.only or j[0] in a.only]
    for src, dst in todo:
        sp = ROOT / src
        if not sp.exists():
            print("skip (missing):", src)
            continue
        print(f"翻译 {src} -> {dst} ...")
        text = sp.read_text(encoding="utf-8")
        tr = translate(llm, text)
        dp = ROOT / dst
        dp.parent.mkdir(parents=True, exist_ok=True)
        # 英文版顶部语言切换（指向中文原文件）
        dp.write_text(tr, encoding="utf-8")
        add_top_link(dp, link_line_en(pathlib.Path(src).name))
        # 中文文件顶部加英文链接（README 除外，单独处理）
        if src != "README.md":
            add_top_link(sp, link_line_zh(pathlib.Path(dst).name))

    # README：英文主入口 + 中文备份
    rp = ROOT / "README.md"
    if not a.only or "README.md" in a.only:
        zh = ROOT / "README.zh-CN.md"
        if not zh.exists():
            zh.write_text(rp.read_text(encoding="utf-8"), encoding="utf-8")
        print("翻译 README.md ...")
        en = translate(llm, zh.read_text(encoding="utf-8"))
        rp.write_text(en, encoding="utf-8")
        add_top_link(rp, "> English | [中文（简体）](README.zh-CN.md)\n")
        add_top_link(zh, "> [English](README.md) | 中文（简体）\n")
        print("README.md = English, README.zh-CN.md = 中文")
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())