# -*- coding: utf-8 -*-
"""运行环境健康检查：agent 进程 / 日志停滞 / HSPICE 工具链。

开源版只保留本地 HSPICE 后端，不再检查 MeQLab 实例（2008/2010）。

用法：
  python tools/health_check.py [--log _内部实验.log] [--stall-min 15]
退出码：0 健康 / 4 异常（停滞或工具链缺失）
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "modules" / "gan"))
from agentic_pkg.config import find_hspice_home


def agents():
    ps = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
          "Where-Object {$_.CommandLine -like '*agentic_gan*'} | "
          "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        if not out:
            return []
        d = json.loads(out)
        return d if isinstance(d, list) else [d]
    except Exception:
        return []


def hspice_ready() -> tuple[bool, str]:
    """HSPICE 工具链检查：可执行文件 + Verilog-A 模型。"""
    try:
        home = pathlib.Path(find_hspice_home())
    except RuntimeError as e:
        return False, str(e)
    com = home / "WIN64" / "hspice.com"
    va = ROOT / "tools" / "vendor" / "asmhemt.va"
    if not com.exists():
        return False, f"hspice.com 不存在：{com}"
    if not va.exists():
        return False, f"asmhemt.va 不存在：{va}"
    return True, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="")
    ap.add_argument("--stall-min", type=float, default=15.0)
    a = ap.parse_args()

    ags = agents()
    log_age = None
    stall = False
    if a.log:
        p = ROOT / a.log
        if p.exists():
            log_age = (time.time() - p.stat().st_mtime) / 60.0
            stall = log_age > a.stall_min

    problems = []
    if not ags:
        problems.append("无 agent 进程")
    if stall:
        problems.append(f"日志 {a.log} 已 {log_age:.1f} 分钟无更新")
    ok, why = hspice_ready()
    if not ok:
        problems.append(why)

    print(json.dumps({
        "agents": len(ags), "hspice_ready": ok, "log": a.log,
        "log_age_min": None if log_age is None else round(log_age, 1),
        "problems": problems,
    }, ensure_ascii=False))
    sys.exit(4 if problems else 0)


if __name__ == "__main__":
    main()