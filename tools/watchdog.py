# -*- coding: utf-8 -*-
"""agent 长跑看护：异常退出自动重启（从最新断点恢复），支持暂停/继续。

开源版固定使用本地 HSPICE 后端（--model-card 必填）。

用法：
  python tools/watchdog.py --project t1_run \
      --data <数据.pms> --model-card <模型卡.lib> \
      --log _t1_run.log --max-restarts 3 --max-runtime 7200

行为：
1. 启动前：若 checkpoints/_live_<project>*.json 存在，生成断点文件
   checkpoints/resume_<project>.json（AGENTIC_GAN_INIT_PARAMS，带设备指纹）；
2. 运行 agent（子进程）；正常退出（0）→ 结束；
3. 异常退出（非 0）或超过 --max-runtime → 从最新断点重启，最多 --max-restarts 次；
4. Ctrl+C 暂停：子进程一起停；下次重跑会从最新 _live 断点恢复。

注意：agent 每次运行会新建带时间戳工程（prepare.reuse_project=false），
断点恢复只恢复参数初值，不恢复 stage/history。
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
# agent 布局：开源包 modules/gan/（优先）或主项目 prototype/
_AGENT_DIR = next((ROOT / c for c in ("modules/gan", "prototype")
                   if (ROOT / c / "agentic_gan.py").exists()),
                  ROOT / "modules/gan")
AGENT = _AGENT_DIR / "agentic_gan.py"
CKPT = _AGENT_DIR / "checkpoints"
PY = sys.executable


def latest_live(project: str) -> pathlib.Path | None:
    fs = sorted(CKPT.glob(f"_live_{project}*.json"))
    return fs[-1] if fs else None


def make_resume(project: str, data: str, out: pathlib.Path) -> bool:
    live = latest_live(project)
    if live is None:
        return False
    r = subprocess.run([PY, str(ROOT / "tools" / "make_resume.py"),
                        "--live", str(live), "--data", data, "--out", str(out)],
                       capture_output=True, text=True, timeout=120)
    print(r.stdout.strip() or r.stderr.strip(), flush=True)
    return out.exists()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--extra", default="", help="额外数据源 pms 路径（CV/T2_CV.pms）")
    ap.add_argument("--log", default="")
    ap.add_argument("--max-restarts", type=int, default=3)
    ap.add_argument("--max-runtime", type=int, default=7200)
    ap.add_argument("--model-card", required=True,
                    help="模型卡 .lib 路径（HSPICE 后端）")
    ap.add_argument("--full-state", action="store_true",
                    help="用完整 state 恢复（checkpoints/_state_<project>.json）；默认只恢复参数")
    ap.add_argument("--init-params", default="",
                    help="首次启动用的固定初值文件（此后重启仍用项目自己的断点）")
    a = ap.parse_args()

    log = pathlib.Path(a.log or f"_{a.project}.log")
    resume = CKPT / f"resume_{a.project}.json"
    extra_json = ""
    if a.extra:
        import json
        extra_json = json.dumps([
            {"name": "t2_cv" if "CV" in pathlib.Path(a.extra).stem else "extra",
             "path": a.extra, "exclude_pages": ["cds"]}], ensure_ascii=False)

    attempts = 0
    while True:
        env = dict(os.environ)
        if extra_json:
            env["AGENTIC_GAN_EXTRA_SOURCES"] = extra_json
        _st = CKPT / f"_state_{a.project}.json"
        if a.full_state and _st.exists():
            env["AGENTIC_GAN_RESUME_STATE"] = str(_st)
            print(f"[watchdog] 完整 state 恢复：{_st}", flush=True)
        elif make_resume(a.project, a.data, resume):
            env["AGENTIC_GAN_INIT_PARAMS"] = str(resume)
            print(f"[watchdog] 参数断点恢复：{resume}", flush=True)
        elif a.init_params and pathlib.Path(a.init_params).exists():
            env["AGENTIC_GAN_INIT_PARAMS"] = a.init_params
            print(f"[watchdog] 使用指定初值文件：{a.init_params}", flush=True)
        else:
            print("[watchdog] 无断点，全新运行", flush=True)

        cmd = [PY, "-u", str(AGENT),
               "--project", a.project, "--data", a.data,
               "--backend", "hspice", "--model-card", a.model_card]
        print(f"[watchdog] 启动（第 {attempts + 1} 次）→ {log}", flush=True)
        t0 = time.time()
        with open(ROOT / log, "a", encoding="utf-8", errors="ignore") as lf:
            try:
                rc = subprocess.call(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT,
                                     timeout=a.max_runtime)
            except subprocess.TimeoutExpired:
                print(f"[watchdog] 超过 {a.max_runtime}s → 重启", flush=True)
                rc = -9
            except KeyboardInterrupt:
                print("[watchdog] 手动暂停（断点在 _live，可随时继续）", flush=True)
                return 0
        dur = time.time() - t0
        print(f"[watchdog] 退出 rc={rc}，用时 {dur / 60:.1f} 分钟", flush=True)
        if rc == 0:
            print("[watchdog] 正常运行结束", flush=True)
            return 0
        attempts += 1
        if attempts > a.max_restarts:
            print(f"[watchdog] 重启已达上限 {a.max_restarts} 次 → 停止", flush=True)
            return 1
        time.sleep(5)


if __name__ == "__main__":
    raise SystemExit(main())
