# -*- coding: utf-8 -*-
"""本地 HSPICE 冒烟测试：验证 ASM-HEMT 能在 HSPICE 上编译并做 DC 扫描。

关键事实（2026-12-17 实测）：
  - 机器上两套 HSPICE：
      T-2022.06-1  -> pVA 生成的 C 代码在 gcc 5.2 上编译失败（不可用）
      V-2023.12-SP2 -> 可用，但运行时需要环境变量
                      installdir_V-2023.12-SP2=<安装目录>
  - License：由本地 FlexLM 服务器提供（需自备 license）。
  - asmhemt.va 经 pVA 编译：5 端口、1118 条行为语句，实例化后 va device=1。

用法：
  .venv/Scripts/python.exe tools/hspice_smoke.py [--asmhemt <path/ascii>] [--workdir <dir>]

退出码 0 表示：license 签出、va 编译、DC sweep 完成、va device>=1。
"""
from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "modules" / "gan"))
from agentic_pkg.config import find_hspice_home

HSPICE_HOME = pathlib.Path(find_hspice_home())
HSPICE_COM = HSPICE_HOME / "WIN64" / "hspice.com"
DEFAULT_VA = ROOT / "tools" / "vendor" / "asmhemt.va"


def _ps(cmd: str, timeout: int = 240) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["powershell", "-NoProfile", "-Command", cmd],
        capture_output=True, text=True, timeout=timeout)


def make_netlist(va: pathlib.Path, out: pathlib.Path) -> pathlib.Path:
    sp = out / "asmhemt_probe.sp"
    sp.write_text(
        "* ASM-HEMT HSPICE smoke\n"
        f".hdl '{va.as_posix()}'\n"
        ".temp 25\n"
        "x1 d g 0 0 dt asmhemt w=2e-4 l=2.5e-7 nf=6\n"
        "+ tnom=25 voff=-2.88 nfactor=0.2 u0=0.074 vsat=1.18e5 rth0=9.6 shmod=1 trapmod=2\n"
        "VD d 0 1.0\n"
        "VG g 0 -3.0\n"
        "vdt dt 0 0\n"
        ".dc VG -3 2 1\n"
        ".print dc i(VD)\n"
        ".end\n",
        encoding="utf-8")
    return sp


def run_with(va: pathlib.Path, work: pathlib.Path) -> int:
    sp = make_netlist(va, work)
    lis = work / "asmhemt_probe.lis"
    # 注意：环境变量名含 '-'，PowerShell 必须用 ${env:name} 花括号语法
    cmd = (f"${{env:installdir_V-2023.12-SP2}}='{HSPICE_HOME}'; "
           f"& '{HSPICE_COM}' '{sp}' -o '{lis}'")
    print(f"[hspice] {HSPICE_COM}")
    r = _ps(cmd)
    txt = lis.read_text(encoding="utf-8", errors="ignore") if lis.exists() else ""
    log = ""
    st0 = work / "asmhemt_probe.st0"
    if st0.exists():
        log = st0.read_text(encoding="utf-8", errors="ignore")

    m_va = re.search(r"va device\s*=\s*(\d+)", txt)
    va_dev = int(m_va.group(1)) if m_va else 0
    concluded = "job concluded" in (txt + log)
    lic = "Checkout 1 hspice" in (txt + log)
    sweep = "sweep: dc" in log
    print(f"  license={lic}  va_device={va_dev}  dc_sweep={sweep}  concluded={concluded}")
    if not (lic and concluded and va_dev >= 1):
        print("  ---- hspice stdout/stderr ----")
        print((r.stdout or "")[:2000])
        print((r.stderr or "")[:2000])
        print(f"  ---- lis tail ----")
        print(txt[-1500:])
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asmhemt", default=str(DEFAULT_VA))
    ap.add_argument("--workdir", default=None)
    a = ap.parse_args()

    va = pathlib.Path(a.asmhemt)
    if not va.exists():
        print(f"ASM-HEMT 源不存在：{va}")
        return 2
    if not HSPICE_COM.exists():
        print(f"HSPICE V-2023 未安装：{HSPICE_COM}")
        return 2
    work = pathlib.Path(a.workdir) if a.workdir else pathlib.Path(
        tempfile.mkdtemp(prefix="hspice_smoke_"))
    work.mkdir(parents=True, exist_ok=True)
    print(f"workdir: {work}")
    rc = run_with(va, work)
    print("OK" if rc == 0 else "FAIL")
    return rc


if __name__ == "__main__":
    sys.exit(main())