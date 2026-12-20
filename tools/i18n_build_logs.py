# -*- coding: utf-8 -*-
"""后端日志双语：从真实运行日志提取中文模板 → LLM 翻译 → 生成
agentic_pkg/log_i18n.py（输出层映射表 + translate()）。

占位约定：第 k 个数字替换为 ⟦k⟧（可打印、不会被翻译改动）；
英文模板里同样保留 ⟦k⟧，运行时回填原始数字。

用法：
  python tools/i18n_build_logs.py [--top 400] [--dry]
  # 日志源：本机运行日志（modules/gan/_run_*.log 等，路径按需修改）
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
import tempfile
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parent.parent
MOD = ROOT / "modules" / "gan"
OUT = MOD / "agentic_pkg" / "log_i18n.py"
TMP = pathlib.Path(tempfile.gettempdir())

NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")

POLICY = """Translate the following Chinese log-line templates into concise English.
Rules:
- The templates contain numbered placeholders like ⟦0⟧ ⟦1⟧ — keep them EXACTLY,
  in the position that matches the meaning.
- Keep identifiers (parameter names, curve keys, file paths, commands, JSON keys)
  unchanged.
- These are console log lines: keep the leading bracket tags ([prepare] etc.)
  and indentation minimal (do not add any).
- Output ONLY a JSON object mapping template -> English template.
"""


def norm(line: str) -> str:
    """数字→⟦k⟧，压缩空白。返回归一化模板。"""
    idx = [0]

    def rep(m):
        k = idx[0]
        idx[0] += 1
        return f"⟦{k}⟧"

    s = NUM_RE.sub(rep, line.strip())
    s = re.sub(r"\s+", " ", s)
    return s


def collect(top: int) -> list[str]:
    sources = sorted(TMP.glob("t1_*.log")) + sorted(MOD.glob("_run_demo*.log"))
    cnt: Counter = Counter()
    seen = set()
    for p in sources:
        try:
            for l in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = l.strip()
                if not re.search(r"[一-鿿]", s):
                    continue
                if s.startswith(("[思考]", "[正文]")):   # LLM 内容，语言跟随提示词
                    continue
                n = norm(s)
                if n in seen:
                    continue
                seen.add(n)
                cnt[n] += 1
        except OSError:
            continue
    return [t for t, _n in cnt.most_common(top)]


def make_llm():
    sys.path.insert(0, str(MOD))
    from agentic_pkg.config import _load_env_file
    _load_env_file(str(MOD / "llm.env"))
    from langchain_anthropic import ChatAnthropic
    return ChatAnthropic(
        model=os.environ.get("AGENTIC_GAN_LLM_MODEL") or "deepseek-flash",
        base_url=os.environ.get("AGENTIC_GAN_LLM_BASE_URL"),
        api_key=os.environ.get("AGENTIC_GAN_LLM_API_KEY"),
        max_tokens=32768, thinking={"type": "disabled"}, timeout=600)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=400)
    ap.add_argument("--batch", type=int, default=40)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()

    templates = collect(a.top)
    print(f"模板：{len(templates)} 条")
    if a.dry:
        for t in templates[:30]:
            print(" ", t[:110])
        return 0

    llm = make_llm()
    # 增量：沿用现有映射，只翻译新增模板
    mapping = {}
    try:
        sys.path.insert(0, str(MOD))
        from agentic_pkg.log_i18n import MAP as _EX
        mapping = {k: v for k, v in _EX.items() if k in set(templates)}
        print(f"沿用已有映射：{len(mapping)} 条")
    except Exception:
        pass
    batches = (len(templates) + a.batch - 1) // a.batch
    for i in range(0, len(templates), a.batch):
        chunk = [t for t in templates[i:i + a.batch] if t not in mapping]
        if not chunk:
            print(f"  批次 {i // a.batch + 1}/{batches}：全部已有，跳过")
            continue
        prompt = POLICY + "\n\n--- 模板（JSON 数组）---\n" + json.dumps(chunk, ensure_ascii=False)
        r = llm.invoke([{"role": "user", "content": prompt}])
        txt = r.content if isinstance(r.content, str) else "".join(
            b.get("text", "") for b in r.content if isinstance(b, dict))
        t = txt.strip()
        j0, j1 = t.find("{"), t.rfind("}")
        try:
            got = json.loads(t[j0:j1 + 1], strict=False)
        except Exception as e:
            print(f"  批次 {i // a.batch + 1}/{batches} 解析失败：{type(e).__name__}")
            continue
        for k, v in got.items():
            if isinstance(v, str) and v.strip() and k in templates:
                # 占位符完整性
                if set(re.findall(r"⟦\d+⟧", k)) == set(re.findall(r"⟦\d+⟧", v)):
                    mapping[k] = v.strip()
        print(f"  批次 {i // a.batch + 1}/{batches}：累计 {len(mapping)}")

    body = [
        "# -*- coding: utf-8 -*-",
        '"""后端日志英文映射（自动生成：tools/i18n_build_logs.py）。',
        "",
        "数字占位约定：第 k 个数字 -> ⟦k⟧；translate() 按归一化模板查表后回填原文数字。",
        "仅 AGENTIC_GAN_PROMPT_LANG=en 时生效；中文模式直通。",
        '"""',
        "from __future__ import annotations",
        "",
        "import os",
        "import re",
        "",
        "LANG = os.environ.get('AGENTIC_GAN_PROMPT_LANG', 'zh').strip().lower()",
        "NUM_RE = re.compile(r'[-+]?\\d+(?:\\.\\d+)?(?:[eE][-+]?\\d+)?')",
        "",
        "# 兜底短语表（模板未命中时应用；覆盖摘要/标点等变体）",
        "PHRASES = [",
        "    ('：', ': '), ('｜', ' | '), ('（', ' ('), ('）', ') '),",
        "    ('，', ', '),",
        "    ('改动 ', 'changed '), ('误差 ', 'error '), ('聚合 ', 'aggregate '),",
        "    ('护栏违反 ', 'guardrails: '), ('护栏违反 无', 'guardrails: none'),",
        "    (' 有效', ' effective'), (' 无效', ' ineffective'),",
        "    ('下一步 ', 'next '), ('因为', 'because'),",
        "    ('校验', 'validation'), ('特征 ', 'features '), ('有值', 'valued'),",
        "    ('护栏通过', 'guardrails passed'), ('最差页', 'worst page'),",
        "    ('决策 ', 'decision '), ('采用初值', 'adopted init'),",
        "    ('候选', 'candidate'), ('收敛', 'converged'),",
        "    ('第 ', 'round '), ('轮', ''), ('次', ''),",
        "]",
        "MAP = " + json.dumps(mapping, ensure_ascii=False, indent=0),
        "",
        "",
        "def _norm(line: str, nums: list) -> str:",
        "    def rep(m):",
        "        nums.append(m.group(0))",
        "        return f'⟦{len(nums) - 1}⟧'",
        "    s = NUM_RE.sub(rep, line.strip())",
        "    return re.sub(r'\\s+', ' ', s)",
        "",
        "",
        "def translate(line: str) -> str:",
        "    \"\"\"en 模式：按模板映射翻译一行，回填数字；未命中时走短语兜底。\"\"\"",
        "    if LANG != 'en':",
        "        return line",
        "    lead = line[:len(line) - len(line.lstrip())]",
        "    nums: list = []",
        "    key = _norm(line, nums)",
        "    en = MAP.get(key)",
        "    if en:",
        "        for i, v in enumerate(nums):",
        "            en = en.replace(f'⟦{i}⟧', v)",
        "        return lead + en",
        "    # 兜底：通用短语替换（覆盖模板变体，如参数名不同的摘要行）",
        "    out = line",
        "    for a, b in PHRASES:",
        "        out = out.replace(a, b)",
        "    return out",
        "",
        "",
        "def install() -> None:",
        "    \"\"\"en 模式：包装 sys.stdout，逐行翻译（不影响 stderr/日志文件）。\"\"\"",
        "    if LANG != 'en':",
        "        return",
        "    import sys as _sys",
        "",
        "    class _W:",
        "        def __init__(self, inner):",
        "            self._inner = inner",
        "            self.encoding = getattr(inner, 'encoding', 'utf-8')",
        "",
        "        def write(self, s):",
        "            try:",
        "                if '\\n' in s:",
        "                    s = '\\n'.join(translate(part) for part in s.split('\\n'))",
        "                else:",
        "                    s = translate(s)   # print() 惯例：先写内容（无换行）再写换行",
        "            except Exception:",
        "                pass",
        "            return self._inner.write(s)",
        "",
        "        def flush(self):",
        "            return self._inner.flush()",
        "",
        "        def reconfigure(self, **kw):",
        "            fn = getattr(self._inner, 'reconfigure', None)",
        "            if fn:",
        "                return fn(**kw)",
        "",
        "        def __getattr__(self, k):",
        "            return getattr(self._inner, k)",
        "",
        "    _sys.stdout = _W(_sys.stdout)",
    ]
    OUT.write_text("\n".join(body) + "\n", encoding="utf-8")
    print(f"生成 {OUT}（{len(mapping)} 条映射）")
    missing = [t for t in templates if t not in mapping]
    print(f"未翻译 {len(missing)} 条；样例：")
    for t in missing[:8]:
        print("  ", t[:100])
    return 0


if __name__ == "__main__":
    sys.exit(main())