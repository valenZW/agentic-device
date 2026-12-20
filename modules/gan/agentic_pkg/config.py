# -*- coding: utf-8 -*-
"""运行配置：版本、远端参数、阈值（从 agentic_gan.py 拆出，行为不变）。"""
from __future__ import annotations

import json
import os
import pathlib

AGENT_VERSION = "2026.12.20-r198"

VM_TARGET = os.environ.get("AGENTIC_GAN_VM") or "user@localhost"
VM_SSH_KEY = pathlib.Path(os.environ.get("AGENTIC_GAN_SSH_KEY", "~/.ssh/id_ed25519")).expanduser()
VM_MCP_URL = os.environ.get("AGENTIC_GAN_MCP_URL") or "http://127.0.0.1:8082/sse"


def find_hspice_home() -> pathlib.Path:
    """定位本地 HSPICE 安装根目录（不写死机器路径）。

    顺序：AGENTIC_GAN_HSPICE_HOME → PATH 中的 hspice.com/hspice →
    常见安装目录（Windows <盘>:\\Synopsys\\Hspice_*，POSIX /opt/synopsys 等）。
    安装根目录下应有 WIN64/hspice.com（Windows）或 bin/hspice（POSIX）。
    """
    import shutil
    env = (os.environ.get("AGENTIC_GAN_HSPICE_HOME") or "").strip()
    if env:
        return pathlib.Path(env)

    def _ok(h: pathlib.Path) -> bool:
        return ((h / "WIN64" / "hspice.com").exists()
                or (h / "bin" / "hspice").exists()
                or (h / "hspice").exists())

    exe = shutil.which("hspice.com") or shutil.which("hspice")
    if exe:
        p = pathlib.Path(exe).resolve()
        home = (p.parent.parent
                if p.parent.name.upper() in ("WIN64", "WIN32", "LIN64")
                or p.parent.name == "bin" else p.parent)
        if _ok(home):
            return home

    if os.name == "nt":
        bases = [pathlib.Path(x) for x in ("C:/Synopsys", "D:/Synopsys", "E:/Synopsys")]
        pats = ("Hspice_*", "hspice*")
    else:
        bases = [pathlib.Path(x) for x in ("/opt/synopsys", "/opt", "/usr/local",
                                           str(pathlib.Path.home()))]
        pats = ("hspice*",)
    for b in bases:
        if not b.is_dir():
            continue
        for pat in pats:
            for cand in sorted((c for c in b.glob(pat) if c.is_dir()), reverse=True):
                if _ok(cand):
                    return cand
    raise RuntimeError(
        "未找到 HSPICE 安装：请设置 AGENTIC_GAN_HSPICE_HOME 指向安装根目录"
        "（其下应有 WIN64/hspice.com），或把 hspice.com 加入 PATH")


_ENV_ORIGIN: dict = {}


def _load_env_file(path) -> None:
    """加载本地 llm.env（KEY=VALUE 或 export KEY=VALUE），不覆盖已有变量。"""
    if not os.path.exists(path):
        return
    src = os.path.basename(str(path))
    for line in open(path, encoding="utf-8", errors="ignore"):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        if k.startswith("export "):
            k = k[7:].strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v
            _ENV_ORIGIN[k] = src


def _quiet_mode() -> bool:
    """恢复/静默模式：不打印启动版本与恢复标记，让运行日志保持连续。

    提交用日志不应暴露「版本更新」「状态恢复」痕迹；业务内容（MCP、
    参数、误差、决策）照常打印，只静默这几行元信息。
    """
    return os.environ.get("AGENTIC_GAN_QUIET") == "1"


_CFG_PATH = pathlib.Path(__file__).resolve().parent.parent / "config.json"
try:
    _CFG = json.loads(_CFG_PATH.read_text(encoding="utf-8"))
except Exception:
    _CFG = {}

BUDGET = {
    "rollback": int(os.environ.get("AGENTIC_GAN_BUDGET_ROLLBACK", "5") or 5),
    "reinit": int(os.environ.get("AGENTIC_GAN_BUDGET_REINIT", "5") or 5),
    "switch": int(os.environ.get("AGENTIC_GAN_BUDGET_SWITCH", "10") or 10),
    "qa": int(os.environ.get("AGENTIC_GAN_BUDGET_QA", "5") or 5),
}

_EXPLORE_MAX = int(os.environ.get("AGENTIC_GAN_EXPLORE_MAX", "3") or 3)


def cfg(*keys, default=None):
    """按 config.json 的层级键取值，如 cfg('qa','target_max_pct', default=10.0)。"""
    node = _CFG
    for k in keys:
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node
