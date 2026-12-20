# -*- coding: utf-8 -*-
"""双语知识库：为 199 个 ASM-HEMT 参数的英文 desc 生成中文 desc_zh。

写入 knowledge/params/all.json 的每个参数条目（新增 desc_zh 字段，不改原字段）。
中文模式（AGENTIC_GAN_PROMPT_LANG=zh，默认）下 catalog 与工具检索读取 desc_zh；
英文模式读取原 desc。生成结果请人工抽检。

用法：
  python tools/i18n_build_knowledge.py            # 生成/补齐 desc_zh
  python tools/i18n_build_knowledge.py --batch 30
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
MOD = ROOT / "modules" / "gan"
ALL = MOD / "knowledge" / "params" / "all.json"

sys.path.insert(0, str(MOD))

POLICY = """Translate the following ASM-HEMT compact-model parameter descriptions
from English to Simplified Chinese. These are short technical descriptions
(e.g., "Cut-off voltage", "Low field mobility", "Thermal Resistance").

Rules:
- Output ONLY a JSON object mapping parameter name -> Chinese description.
- Keep well-known acronyms and identifiers in English (e.g., HEMT, 2DEG, DIBL,
  NDC, D-mode, Cg, access).
- Keep the translation concise (same as the original: a short noun phrase).
- Do not add explanations.
"""


def make_llm():
    from agentic_pkg.config import _load_env_file
    _load_env_file(str(MOD / "llm.env"))
    from langchain_anthropic import ChatAnthropic
    return ChatAnthropic(
        model=os.environ.get("AGENTIC_GAN_LLM_MODEL") or "deepseek-flash",
        base_url=os.environ.get("AGENTIC_GAN_LLM_BASE_URL"),
        api_key=os.environ.get("AGENTIC_GAN_LLM_API_KEY"),
        max_tokens=8192, thinking={"type": "disabled"}, timeout=300)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=25)
    a = ap.parse_args()

    data = json.loads(ALL.read_text(encoding="utf-8"))
    params = data.get("params") or {}
    todo = {n: p.get("desc") for n, p in params.items()
            if p.get("desc") and not p.get("desc_zh")}
    print(f"待翻译：{len(todo)} / {len(params)} 条")
    if not todo:
        return 0

    llm = make_llm()
    names = list(todo)
    done = 0
    for i in range(0, len(names), a.batch):
        chunk = {n: todo[n] for n in names[i:i + a.batch]}
        prompt = POLICY + "\n\n--- 原文 ---\n" + json.dumps(chunk, ensure_ascii=False)
        r = llm.invoke([{"role": "user", "content": prompt}])
        txt = r.content if isinstance(r.content, str) else "".join(
            b.get("text", "") for b in r.content if isinstance(b, dict))
        t = txt.strip()
        i0, j0 = t.find("{"), t.rfind("}")
        try:
            got = json.loads(t[i0:j0 + 1], strict=False)
        except Exception as e:
            print(f"  批次 {i // a.batch} 解析失败：{type(e).__name__}，跳过")
            continue
        for n, v in got.items():
            if n in params and isinstance(v, str) and v.strip():
                params[n]["desc_zh"] = v.strip()
                done += 1
        print(f"  批次 {i // a.batch + 1}/{(len(names) + a.batch - 1) // a.batch}：累计 {done}")

    ALL.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n",
                   encoding="utf-8")
    missing = [n for n in names if not (params.get(n) or {}).get("desc_zh")]
    print(f"完成：{done}/{len(todo)}；缺失 {len(missing)}")
    for n in missing[:8]:
        print("  缺:", n)
    return 0


if __name__ == "__main__":
    sys.exit(main())