# -*- coding: utf-8 -*-
"""实验：批量偏置实例法在 HSPICE 上复现 MeQLab CV 数据（拟合卡）。

一次 AC 仿真放 N 个器件副本（各偏置独立），两次激励得 Y 矩阵，提取：
    Cgg = Im(i(VG))/ω   (VG 激励)
    Cgd = Im(i(VG))/ω   (VD 激励, VG ac=0)
    Cdd = -Im(i(VD))/ω  (VD 激励)
    Cgs = Cgg - Cgd ;  Cds = Cdd - Cgd
与 cv_cw/{cgs,cgd,cds}_vds_vgs_T25.pms 逐点比对。

用法: python tools/exp_cv_hspice.py --card <card.lib> --cv-dir <cv_cw 目录>
"""
from __future__ import annotations

import argparse
import math
import os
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
ENV = "installdir_V-2023.12-SP2"
VA = ROOT / "tools" / "vendor" / "asmhemt.va"

_SCALE = {"t": 1e12, "g": 1e9, "meg": 1e6, "k": 1e3, "m": 1e-3,
          "u": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15, "a": 1e-18, "x": 1e6}
_NUM = re.compile(r"^([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)(meg|t|g|k|u|n|p|f|a|x|m)?$")


def num(tok: str) -> float:
    m = _NUM.match(tok.strip())
    if not m:
        raise ValueError(tok)
    return float(m.group(1)) * (_SCALE[m.group(2)] if m.group(2) else 1.0)


def load_pms(path: pathlib.Path) -> list[tuple[float, float]]:
    pts = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("//") or s.startswith("{"):
            continue
        t = s.split()
        if len(t) >= 2:
            pts.append((float(t[0]), float(t[1])))
    return pts


def run(netlist: str, work: pathlib.Path, tag: str) -> str:
    sp = work / f"{tag}.sp"
    lis = work / f"{tag}.lis"
    sp.write_text(netlist, encoding="utf-8")
    cmd = (f"${{env:{ENV}}}='{HSPICE_HOME}'; "
           f"& '{HSPICE_COM}' '{sp}' -o '{lis}'")
    subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                   capture_output=True, text=True, timeout=900)
    if not lis.exists():
        raise RuntimeError(f"无输出：{lis}")
    return lis.read_text(encoding="utf-8", errors="ignore")


def parse_ac(text: str, n: int) -> list[tuple[float, float]]:
    """返回 per-copy [(i_vd_mag, ph_vd_deg, i_vg_mag, ph_vg_deg), ...]（单频点）。

    实测 V-2023：`.print ac` 的多组变量会被拆成每副本一个 x…y 小表
    （freq + 4 列），按副本顺序排列。
    """
    blocks: list[list[float]] = []
    cur: list[float] | None = None
    in_tab = False
    for ln in text.splitlines():
        s = ln.strip()
        if s == "x":
            in_tab = True
            cur = []
            continue
        if s == "y":
            in_tab = False
            if cur:
                blocks.append(cur)
            continue
        if in_tab:
            toks = s.split()
            if len(toks) == 5:          # freq + 4 数据列
                try:
                    cur = [num(t) for t in toks]
                except ValueError:
                    pass
    if len(blocks) != n:
        raise RuntimeError(f"AC 表块数 {len(blocks)} ≠ 副本数 {n}")
    out = []
    for r in blocks:
        mag_d, ph_d, mag_g, ph_g = r[1:5]
        out.append((mag_d, ph_d, mag_g, ph_g))
    return out


def build_netlist(vds_list, vgs: float, ac_d: float, ac_g: float,
                  card: pathlib.Path, w: str, l: str, nf: int, freq: str) -> str:
    lines = [
        "* CV batch-bias experiment",
        f".hdl '{VA.as_posix()}'",
        f".include '{card.as_posix()}'",
        ".temp 25",
    ]
    for i, vds in enumerate(vds_list):
        lines.append(f"X{i} d{i} g{i} 0 0 dt{i} MYHEMT w={w} l={l} nf={nf}")
        lines.append(f"VD{i} d{i} 0 {vds:.6g} ac {ac_d}")
        lines.append(f"VG{i} g{i} 0 {vgs:.6g} ac {ac_g}")
        lines.append(f"rdt{i} dt{i} 0 1e9")
    lines.append(f".ac lin 1 {freq} {freq}")
    vars_ = []
    for i in range(len(vds_list)):
        vars_ += [f"im(VD{i})", f"ip(VD{i})", f"im(VG{i})", f"ip(VG{i})"]
    chunk, first = [], True
    for v in vars_:
        chunk.append(v)
        if len(chunk) == 8:
            lines.append((".print ac " if first else "+ ") + " ".join(chunk))
            chunk = []
            first = False
    if chunk:
        lines.append((".print ac " if first else "+ ") + " ".join(chunk))
    lines.append(".end")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freq", default="1meg")
    ap.add_argument("--card", required=True,
                    help="模型卡 .lib（中文路径请先复制到 ASCII 目录）")
    ap.add_argument("--cv-dir", required=True,
                    help="CV 数据目录（含 cgs/cgd/cds_vds_vgs_T25.pms）")
    ap.add_argument("--vgs", type=float, default=-6.0)
    ap.add_argument("--workdir", default=None)
    a = ap.parse_args()

    card = pathlib.Path(a.card)
    if not card.exists():
        print(f"卡不存在：{card}（中文路径请先复制到 ASCII 目录）")
        return 2
    cv_dir = pathlib.Path(a.cv_dir)
    data = {k: load_pms(cv_dir / f"{k}_vds_vgs_T25.pms")
            for k in ("cgs", "cgd", "cds")}
    vds_list = [x for x, _y in data["cgs"]]
    ds = {k: [y for _x, y in v] for k, v in data.items()}
    print(f"数据：{len(vds_list)} 点，Vds {vds_list[0]}..{vds_list[-1]}，Vgs={a.vgs}")

    work = pathlib.Path(a.workdir or tempfile.mkdtemp(prefix="cv_exp_"))
    work.mkdir(parents=True, exist_ok=True)
    print(f"workdir: {work}")

    # 网表 A：VD 激励；网表 B：VG 激励
    spA = build_netlist(vds_list, a.vgs, 1, 0, card, "2e-04", "0.25u", 6, a.freq)
    spB = build_netlist(vds_list, a.vgs, 0, 1, card, "2e-04", "0.25u", 6, a.freq)
    print("跑网表 A（VD 激励）...")
    tA = run(spA, work, "cvA")
    print("跑网表 B（VG 激励）...")
    tB = run(spB, work, "cvB")
    print(f"  A concluded={'job concluded' in tA}  B concluded={'job concluded' in tB}")
    A = parse_ac(tA, len(vds_list))
    B = parse_ac(tB, len(vds_list))

    f = {"1meg": 1e6, "1k": 1e3, "10k": 1e4, "100k": 1e5}.get(a.freq, 1e6)
    w = 2 * math.pi * f
    cgs_m, cgd_m, cds_m = [], [], []
    for i in range(len(vds_list)):
        md, pd, mg, pg = A[i]          # VD 激励
        mg2, pg2 = B[i][2], B[i][3]    # VG 激励
        # 符号约定（HSPICE i() 是流入源的电流 = -器件端电流）：
        # VD 激励：i(VG) = +jωCgd → Cgd = +Im(i(VG))/ω；Cdd = -Im(i(VD))/ω
        # VG 激励：i(VG) = -jωCgg → Cgg = -Im(i(VG))/ω
        cdd = -(md * math.sin(math.radians(pd))) / w
        cgd = (mg * math.sin(math.radians(pg))) / w
        cgg = -(mg2 * math.sin(math.radians(pg2))) / w
        cgs_m.append(cgg - cgd)
        cgd_m.append(cgd)
        cds_m.append(cdd - cgd)

    def rms_rel(model, data_y):
        m = [abs(a - b) / max(abs(b), 1e-30) for a, b in zip(model, data_y)]
        return math.sqrt(sum(v * v for v in m) / len(m)), max(m)

    print(f"\n{'Vds':>8} {'Cgs(m)':>12} {'Cgs(d)':>12} {'Cgd(m)':>12} {'Cgd(d)':>12} {'Cds(m)':>12} {'Cds(d)':>12}")
    for i in range(0, len(vds_list), 13):
        print(f"{vds_list[i]:8.3f} {cgs_m[i]:12.4e} {ds['cgs'][i]:12.4e} "
              f"{cgd_m[i]:12.4e} {ds['cgd'][i]:12.4e} {cds_m[i]:12.4e} {ds['cds'][i]:12.4e}")
    for k, m in (("cgs", cgs_m), ("cgd", cgd_m), ("cds", cds_m)):
        r, mx = rms_rel(m, ds[k])
        print(f"{k}: RMS 相对误差 = {r:.2%}  最大 = {mx:.2%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())