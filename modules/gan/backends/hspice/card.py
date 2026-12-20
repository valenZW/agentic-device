# -*- coding: utf-8 -*-
"""模型卡（HSpice .lib）解析与生成。"""
from __future__ import annotations

import pathlib
import re

_MODEL_HDR_RE = re.compile(r"\.model\s+(\S+)\s+nmos\s+level\s*=\s*81", re.I)
_KV_RE = re.compile(r"([A-Za-z_]\w*)\s*=\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)"
                    r"(?:[eE][-+]?\d+)?)")
_SUBCKT_RE = re.compile(
    r"\.SUBCKT\s+\S+.*?w\s*=\s*([\d.eE+-]+).*?l\s*=\s*([\d.eE+-]+)",
    re.I | re.S)


def parse_card(path: str | pathlib.Path) -> dict:
    """解析 HSpice .lib 模型卡。

    返回 {"model_name", "params": {k: float}, "w": 默认宽, "l": 默认长}。
    params 来自 `.model ... level=81` 语句及其 `+` 续行（与 MeQLab 同一张卡）。
    """
    text = pathlib.Path(path).read_text(encoding="utf-8", errors="ignore")
    m = _MODEL_HDR_RE.search(text)
    if not m:
        raise RuntimeError(f"模型卡里找不到 `.model <name> nmos level=81`：{path}")
    model_name = m.group(1)
    # 取 .model 之后所有以 + 开头的续行（到下一条以 . 开头的语句为止）。
    # 注意卡里 .model 行与第一条 `+` 续行之间常有空行，空行要跳过而不是终止。
    head_rest = text[m.end():]
    lines = [head_rest.splitlines()[0]]
    started = False
    for ln in head_rest.splitlines()[1:]:
        s = ln.strip()
        if s.startswith("+"):
            lines.append(s[1:])
            started = True
        elif not s:
            continue
        elif s.startswith(".") or s.startswith("*"):
            break
        elif started:
            break
    body = " ".join(lines)
    params = {}
    for k, v in _KV_RE.findall(body):
        kl = k.lower()
        if kl in ("level", "version"):
            continue
        params[kl] = float(v)
    w = l = None
    ms = _SUBCKT_RE.search(text)
    if ms:
        try:
            w, l = float(ms.group(1)), float(ms.group(2))
        except ValueError:
            pass
    return {"model_name": model_name, "params": params, "w": w, "l": l}


def inject_switch_defaults(params: dict) -> list:
    """给卡片参数补齐缺失的效应开关（知识库 is_switch 清单 + 默认值）。

    背景：HSPICE 后端只写 params 进 .model 行；若交付卡没带开关参数，
    setp 会被拒绝、getp 恒为 None，开关从未真正生效（2026-12-19 实测：
    本地轮次 rdsmod/trapmod 全部静默未应用）。补齐后：默认状态=默认值起步，
    人工锁定（config/env）或 LLM 依数据选择的值都能真正生效。
    已有条目绝不覆盖。
    """
    try:
        from agentic_pkg.knowledge import kb_params
        kb = kb_params() or {}
    except Exception:
        return []
    added = []
    for k, v in kb.items():
        if not (isinstance(v, dict) and v.get("is_switch")):
            continue
        if k in params:
            continue
        d = v.get("default")
        try:
            params[k] = float(d) if d is not None else 0.0
            added.append(k)
        except (TypeError, ValueError):
            params[k] = 0.0
            added.append(k)
    return added


def model_lines(model_name: str, params: dict) -> list[str]:
    """.model 语句 + 参数续行（每行 ≤8 个参数，避免超长行）。"""
    lines = [f".model {model_name} nmos level=81"]
    chunk: list[str] = []
    for k, v in sorted(params.items()):
        if v is None:
            continue
        chunk.append(f"{k}={v:.10g}")
        if len(chunk) >= 8:
            lines.append("+ " + " ".join(chunk))
            chunk = []
    if chunk:
        lines.append("+ " + " ".join(chunk))
    return lines


def export_lib_text(model_name: str, params: dict, w: float, l: float) -> str:
    """导出 MeQLab/HSPICE 通用交付卡（SUBCKT + level=81）。"""
    mname = f"{model_name}_INT"
    lines = [
        "* AgenticDevice 交付卡（HSPICE 本地后端导出）",
        f".SUBCKT {model_name} d0 g0 s0 b0 dt w={w:.10g} l={l:.10g}",
        "",
        f"xh d0 g0 s0 b0 dt {mname} w=w l=l nf=1",
        "",
        f".model {mname} nmos level=81 version=101.0",
        "",
    ]
    chunk: list[str] = []
    for k, v in sorted(params.items()):
        if v is None:
            continue
        chunk.append(f"{k}={v:.10g}")
        if len(chunk) >= 8:
            lines.append("+" + " ".join(chunk))
            chunk = []
    if chunk:
        lines.append("+" + " ".join(chunk))
    lines += ["", f".ENDS {model_name}", ""]
    return "\n".join(lines)