# -*- coding: utf-8 -*-
"""从运行断点生成 AGENTIC_GAN_INIT_PARAMS 文件（带设备指纹）。

用法：
  python tools/make_resume.py --live checkpoints/_live_<project>*.json \
      --data <data.pms> \
      --out checkpoints/resume_<project>.json

说明：
- 优先用 _live（每轮落盘，最新）；没有则用 agent_*_params.json。
- 生成 {"_device": {...}, "param": value, ...}，agent 启动时会校验指纹，
  不符直接拒绝（防止跨器件带答案）。
- 只写数值参数；stage/history 不恢复——恢复语义是「从已有参数继续」，
  不是精确断点（LangGraph state 不落盘）。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
# 兼容两种布局：开源包 modules/gan/（优先）与主项目 prototype/
for _cand in ("modules/gan", "prototype"):
    if (ROOT / _cand / "agentic_gan.py").exists():
        sys.path.insert(0, str(ROOT / _cand))
        break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", default="")
    ap.add_argument("--params", default="")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", default="", help="额外覆盖，如 voff=-2.6,u0=0.03")
    a = ap.parse_args()

    import agentic_gan as ag

    src = a.live or a.params
    if not src:
        sys.exit("必须给 --live 或 --params")
    d = json.loads(pathlib.Path(src).read_text(encoding="utf-8"))
    params = d.get("params") or d.get("best_params") or {}
    clean = {}
    for k, v in params.items():
        if str(k).startswith("_"):
            continue
        try:
            clean[str(k)] = float(v)
        except (TypeError, ValueError):
            continue
    for kv in [x for x in a.extra.split(",") if x.strip()]:
        k, v = kv.split("=", 1)
        clean[k.strip()] = float(v)

    fp = ag._device_fingerprint(a.data)
    out = {"_device": fp, **clean}
    p = pathlib.Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"断点文件：{p}（{len(clean)} 个参数，device={fp}）")


if __name__ == "__main__":
    main()
