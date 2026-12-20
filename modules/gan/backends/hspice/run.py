# -*- coding: utf-8 -*-
"""HSPICE 子进程执行与错误分类。"""
from __future__ import annotations

import os
import pathlib
import re
import subprocess
import time

# Windows：无控制台环境下（pythonw 启动的 agent）调 console 程序
# （powershell / hspice.com）默认会弹黑窗口；显式禁止。
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


class UnsimulatablePoint(RuntimeError):
    """参数点被 VA 参数校验拒绝（如开区间边界 0），属候选失败而非运行故障。"""


class Runner:
    """串行执行网表；固定文件名复用 VA 编译缓存（.pvadir）。"""

    ENV_VAR = "installdir_V-2023.12-SP2"

    def __init__(self, hspice_home: str | pathlib.Path,
                 workdir: str | pathlib.Path):
        self.home = pathlib.Path(hspice_home)
        self.com = self.home / "WIN64" / "hspice.com"
        self.workdir = pathlib.Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.runs = 0
        self.seconds = 0.0

    def run(self, text: str, timeout: float = 900) -> str:
        """写入 sim.sp → 执行 → 返回 .lis 文本。"""
        if not self.com.exists():
            raise RuntimeError(f"HSPICE 未安装：{self.com}")
        sp = self.workdir / "sim.sp"
        lis = sp.with_suffix(".lis")
        sp.write_text(text, encoding="utf-8")
        if lis.exists():
            lis.unlink()
        cmd = (f"${{env:{self.ENV_VAR}}}='{self.home}'; "
               f"& '{self.com}' '{sp}' -o '{lis}'")
        t0 = time.time()
        r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                           capture_output=True, text=True, timeout=timeout,
                           creationflags=_NO_WINDOW)
        dt = time.time() - t0
        self.runs += 1
        self.seconds += dt
        if not lis.exists():
            raise RuntimeError(
                f"HSPICE 无输出文件 {lis}；stdout: {(r.stdout or '')[-500:]}")
        return lis.read_text(encoding="utf-8", errors="ignore")


def classify_error(lis_text: str, name: str) -> None:
    """无数据行时调用：把 VA 参数越界与真故障区分开。"""
    if "Out of range" in lis_text:
        m = re.search(r"Out of range:[^\n]*", lis_text)
        raise UnsimulatablePoint((m.group(0) if m else "VA 参数越界")[:160])
    if "concluded" not in lis_text and "error" in lis_text.lower():
        raise RuntimeError(
            f"HSPICE 仿真失败（{name}），.lis 摘要：\n{lis_text[-1200:]}")