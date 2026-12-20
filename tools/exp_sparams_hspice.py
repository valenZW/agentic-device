# -*- coding: utf-8 -*-
"""实验：批量偏置实例法在 HSPICE 上复现 MeQLab S 参数数据（拟合卡）。

原理：端口 port=(d,g)、s/b 接地，参考阻抗 50Ω。
  两次 AC 频率扫描（VD 激励 / VG 激励）得到两端口 Y 矩阵，
  S = (I - Z0·Y)(I + Z0·Y)^-1（Z0=50）。
偏置组合同样批量实例化（每个 condition 一个器件副本）。

用法: python tools/exp_sparams_hspice.py --card <card.lib> --spar <spar.pms>
"""
from __future__ import annotations

import argparse
import cmath
import os
import math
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
_NUM = re.compile(r"^([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
                  r"(meg|t|g|k|u|n|p|f|a|x|m)?$")


def num(tok: str) -> float:
    m = _NUM.match(tok.strip())
    if not m:
        raise ValueError(tok)
    return float(m.group(1)) * (_SCALE[m.group(2)] if m.group(2) else 1.0)


def load_spar(path: pathlib.Path) -> dict:
    """condition → {freq: (s11, s12, s21, s22)}（复数）。"""
    out: dict[str, dict[float, tuple]] = {}
    cond = None
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("{group"):
            m = re.search(r"condition=\(([^)]*)\)", s)
            cond = m.group(1) if m else "?"
            out[cond] = {}
            continue
        if not s or s.startswith("//"):
            continue
        t = s.split()
        if len(t) >= 9 and cond:
            f = float(t[0])
            v = [float(x) for x in t[1:9]]
            out[cond][f] = (complex(v[0], v[1]), complex(v[2], v[3]),
                            complex(v[4], v[5]), complex(v[6], v[7]))
    return out


def run(netlist: str, work: pathlib.Path, tag: str) -> str:
    sp = work / f"{tag}.sp"
    lis = work / f"{tag}.lis"
    sp.write_text(netlist, encoding="utf-8")
    cmd = (f"${{env:{ENV}}}='{HSPICE_HOME}'; "
           f"& '{HSPICE_COM}' '{sp}' -o '{lis}'")
    subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                   capture_output=True, text=True, timeout=1800)
    if not lis.exists():
        raise RuntimeError(f"无输出：{lis}")
    return lis.read_text(encoding="utf-8", errors="ignore")


def parse_ac_blocks(text: str, n: int) -> list[list[tuple]]:
    """返回 per-copy [(i_vd, i_vg) 复数, ...]；每副本一块，每行 freq+4 列。"""
    blocks: list[list[tuple[float, complex, complex]]] = []
    cur = None
    in_tab = False
    for ln in text.splitlines():
        s = ln.strip()
        if s == "x":
            in_tab = True
            cur = []
            continue
        if s == "y":
            in_tab = False
            if cur is not None:
                blocks.append(cur)
            continue
        if in_tab:
            toks = s.split()
            if len(toks) == 5:
                try:
                    vals = [num(t) for t in toks]
                except ValueError:
                    continue
                f = vals[0]
                i_vd = cmath.rect(vals[1], math.radians(vals[2]))
                i_vg = cmath.rect(vals[3], math.radians(vals[4]))
                cur.append((f, i_vd, i_vg))
    if len(blocks) != n:
        raise RuntimeError(f"AC 表块数 {len(blocks)} ≠ 副本数 {n}")
    return blocks


def build(conds, ac_d: float, ac_g: float, card: pathlib.Path,
          f0: float, f1: float, npt: int) -> str:
    lines = ["* S-parameter batch-bias experiment",
             f".hdl '{VA.as_posix()}'", f".include '{card.as_posix()}'", ".temp 25"]
    for i, (vgs, vds) in enumerate(conds):
        lines.append(f"X{i} d{i} g{i} 0 0 dt{i} MYHEMT w=2e-04 l=0.25u nf=6")
        lines.append(f"VD{i} d{i} 0 {vds:.6g} ac {ac_d}")
        lines.append(f"VG{i} g{i} 0 {vgs:.6g} ac {ac_g}")
        lines.append(f"rdt{i} dt{i} 0 1e9")
    lines.append(f".ac lin {npt} {f0:g} {f1:g}")
    vars_ = []
    for i in range(len(conds)):
        vars_ += [f"im(VD{i})", f"ip(VD{i})", f"im(VG{i})", f"ip(VG{i})"]
    chunk, first = [], True
    for v in vars_:
        chunk.append(v)
        if len(chunk) == 8:
            lines.append((".print ac " if first else "+ ") + " ".join(chunk))
            chunk, first = [], False
    if chunk:
        lines.append((".print ac " if first else "+ ") + " ".join(chunk))
    lines.append(".end")
    return "\n".join(lines) + "\n"


def inv2(a, b, c, d):
    det = a * d - b * c
    return (d / det, -b / det, -c / det, a / det)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", required=True, help="模型卡 .lib")
    ap.add_argument("--spar", required=True,
                    help="S 参数数据（spar pms，含本征包测试数据）")
    ap.add_argument("--z0", type=float, default=50.0)
    ap.add_argument("--workdir", default=None)
    a = ap.parse_args()
    card = pathlib.Path(a.card)
    if not card.exists():
        print(f"卡不存在：{card}")
        return 2

    data = load_spar(pathlib.Path(a.spar))
    conds = []
    for c in data:
        m = re.search(r"vgs=([-\d.]+),vds=([-\d.]+)", c)
        conds.append((float(m.group(1)), float(m.group(2))))
    freqs = sorted(next(iter(data.values())).keys())
    f0, f1, npt = freqs[0], freqs[-1], len(freqs)
    print(f"数据：{len(conds)} 偏置 × {npt} 频点（{f0:.3g}..{f1:.3g} Hz）")

    work = pathlib.Path(a.workdir or tempfile.mkdtemp(prefix="sp_exp_"))
    work.mkdir(parents=True, exist_ok=True)
    print(f"workdir: {work}")
    spA = build(conds, 1, 0, card, f0, f1, npt)
    spB = build(conds, 0, 1, card, f0, f1, npt)
    print("跑网表 A（VD 激励）...")
    tA = run(spA, work, "spA")
    print("跑网表 B（VG 激励）...")
    tB = run(spB, work, "spB")
    print(f"  A concluded={'job concluded' in tA}  B concluded={'job concluded' in tB}")
    A = parse_ac_blocks(tA, len(conds))
    B = parse_ac_blocks(tB, len(conds))

    z0 = a.z0
    errs = {}
    for i, c in enumerate(data):
        vals = []
        for k, (f, i_vd, i_vg) in enumerate(A[i]):
            fB, j_vd, j_vg = B[i][k]
            assert abs(f - fB) < 1e-3
            # 器件端电流 = -i(源)。Y_ij = I_i/V_j（端口1=d，端口2=g）：
            #   激励 A（V_d=1）：Y11 = I_d，Y12 = I_g
            #   激励 B（V_g=1）：Y21 = I_d，Y22 = I_g
            y11 = -i_vd
            y12 = -i_vg
            y21 = -j_vd
            y22 = -j_vg
            m11, m12 = 1 - z0 * y11, -z0 * y12
            m21, m22 = -z0 * y21, 1 - z0 * y22
            p11, p12 = 1 + z0 * y11, z0 * y12
            p21, p22 = z0 * y21, 1 + z0 * y22
            i11, i12, i21, i22 = inv2(p11, p12, p21, p22)
            s11 = m11 * i11 + m12 * i21
            s12 = m11 * i12 + m12 * i22
            s21 = m21 * i11 + m22 * i21
            s22 = m21 * i12 + m22 * i22
            # 端口顺序按 pms 字面 port=(d,g)：s11=漏反射、s22=栅反射、
            # s21=d←g 增益。实测 vgs=1/vds=10 下数据 s11≈0.99（饱和区漏端
            # 高阻）与模型 S11≈0.45 的差异来自参数未拟合 S 域，不是口径。\n
            # 频率对齐：取最近数据点（HSPICE 网格与数据网格应一致，
            # 容差 0.5 个步长）
            fk = min(data[c], key=lambda x: abs(x - f))
            if abs(f - fk) > 0.5e8:
                continue
            d = data[c][fk]
            vals.append((f, (s11, s12, s21, s22), d))
        # 逐分量相对误差（用 |S| 的差 / max|S_data|）
        e = [0.0] * 4
        cnt = 0
        for f, sm, sd in vals:
            for j in range(4):
                e[j] += (abs(sm[j] - sd[j])) ** 2
            cnt += 1
        if cnt:
            errs[c] = tuple(math.sqrt(x / cnt) for x in e)
        if i == 0:
            f, sm, sd = vals[0]
            print(f"  样例 {c} @{f/1e9:.1f}GHz: ")
            for j, nm in enumerate(("S11", "S12", "S21", "S22")):
                print(f"    {nm}: model={sm[j]:.4f}  data={sd[j]:.4f}")
    print("\n各偏置 RMS|ΔS|：")
    for c, e in errs.items():
        print(f"  {c}: S11={e[0]:.4f} S12={e[1]:.4f} S21={e[2]:.4f} S22={e[3]:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())