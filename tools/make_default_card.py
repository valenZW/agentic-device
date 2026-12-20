# -*- coding: utf-8 -*-
"""从 asmhemt.va 的 MPR 宏默认值生成 ASM-HEMT 默认参数卡（.lib）。

用途：提参测试的「基线卡」——与任何 truth 卡无关，agent 必须从数据里
把参数拉回来。输出卡与 MeQLab/HSPICE 通用格式一致（SUBCKT + level=81）。

用法：
    .venv/Scripts/python.exe tools/make_default_card.py [--va <asmhemt.va>] [--out <card.lib>]
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_VA = ROOT / "tools" / "vendor" / "asmhemt.va"
DEFAULT_OUT = ROOT / "tools" / "vendor" / "card_asm_default.lib"

# `MPRcc( voff ,-2.0 ,"V" ,-100.0 ,5 ," Cut-off voltage" )
# `MPRnb(nam,def,uni,des)
# 只取 model parameter（MPRxx）；实例参数 IPRxx 不进 .model。
_MPR_RE = re.compile(r"`MPR(?:nb|ex|cc|oo|co|oc)\s*\(\s*"
                     r"([A-Za-z_]\w*)\s*,\s*([-+0-9.eE]+)\s*,")


def parse_defaults(va: pathlib.Path) -> dict[str, float]:
    text = va.read_text(encoding="utf-8", errors="ignore")
    out = {}
    for name, val in _MPR_RE.findall(text):
        try:
            out[name] = float(val)
        except ValueError:
            continue
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--va", default=str(DEFAULT_VA))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--w", default="0.0012", help="SUBCKT 默认宽（米）")
    ap.add_argument("--l", default="2.5e-07", help="SUBCKT 默认长（米）")
    a = ap.parse_args()

    va = pathlib.Path(a.va)
    if not va.exists():
        print(f"VA 源不存在：{va}")
        return 2
    params = parse_defaults(va)
    if not params:
        print("未解析到任何 MPR 参数")
        return 2

    lines = [
        "* ASM-HEMT 默认参数卡（由 asmhemt.va 的 MPR 宏默认值生成）",
        "* 用途：提参基线卡，与任何 truth 卡无关",
        "",
        f".SUBCKT MYHEMT d0 g0 s0 b0 dt w={a.w} l={a.l}",
        "",
        "xh d0 g0 s0 b0 dt ASMHEMT_INT w=w l=l nf=1",
        "",
        ".model ASMHEMT_INT nmos level=81 version=101.0",
        "",
    ]
    chunk: list[str] = []
    for k in sorted(params):
        chunk.append(f"{k}={params[k]:.10g}")
        if len(chunk) >= 8:
            lines.append("+" + " ".join(chunk))
            chunk = []
    if chunk:
        lines.append("+" + " ".join(chunk))
    lines += ["", ".ENDS MYHEMT", ""]

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"默认卡 → {out}（{len(params)} 个参数）")
    for k in ("voff", "nfactor", "u0", "vsat", "rth0", "lsg", "ldg", "tbar"):
        if k in params:
            print(f"  {k} = {params[k]:g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())