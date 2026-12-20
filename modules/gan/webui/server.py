# -*- coding: utf-8 -*-
"""AgenticDevice-GaN 轻量 Web 控制台（零依赖，标准库实现）。

用法：
    python modules/gan/webui/server.py                 # 默认 http://127.0.0.1:8090
    python modules/gan/webui/server.py --port 8091

功能：
    /            控制台页面
    /run         POST 启动 Agent 子进程（本地 HSPICE 后端）
    /stop        POST 终止
    /follow      POST 跟随外部启动的日志文件
    /stream      GET  SSE 实时日志
    /state       GET  最新 checkpoint 状态快照
    /status      GET  运行状态（含外部 CLI 启动的 agent）
    /mcp         GET  最近的调用记录（journal / MCP 记录）
    /control     GET/POST 控制标记（pause / stop_best / clear）
"""
import argparse
import ast
import glob
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MOD = Path(__file__).resolve().parent.parent          # modules/gan
CKPT = MOD.parent / "checkpoints"                     # agent 的 checkpoint 目录
AGENT = MOD / "agentic_gan.py"
FORM_FILE = CKPT / "_webui_form.json"                 # 上次使用的运行表单（预填）


def _agent_python() -> str:
    """agent 子进程的解释器：必须装好依赖（langchain 等）。

    优先级：AGENTIC_GAN_PY 环境变量 → 包根及上两级目录的 .venv → 当前解释器。
    （上两级兼容「共享 venv 放在仓库根」的布局；server 自己只需标准库。）
    """
    env_py = os.environ.get("AGENTIC_GAN_PY")
    if env_py and Path(env_py).exists():
        return env_py
    root = Path(__file__).resolve().parents[3]        # 开源包根
    for base in (root, root.parent, root.parent.parent):
        for cand in (base / ".venv" / "Scripts" / "python.exe",
                     base / ".venv" / "bin" / "python"):
            if cand.exists():
                return str(cand)
    return sys.executable


PY = _agent_python()
INDEX = Path(__file__).resolve().parent / "index.html"
INDEX_EN = Path(__file__).resolve().parent / "index.en.html"
DEFAULT_CARD = MOD.parent.parent / "tools" / "vendor" / "card_asm_default.lib"
# 前端语言：与提示词/知识库共用同一开关（zh 默认 | en）
UI_LANG = os.environ.get("AGENTIC_GAN_PROMPT_LANG", "zh").strip().lower()
UI_LANG = "en" if UI_LANG == "en" else "zh"


def _t(zh: str, en: str) -> str:
    """界面语言选择（与前端/提示词同一个开关）。"""
    return en if UI_LANG == "en" else zh

# 空闲自动退出：所有页面关闭后若干秒自动停止控制台（0 = 常驻）。
# 目的：不残留后台实例，下次启动必然拿到本次选择的语言。
IDLE_EXIT = float(os.environ.get("WEBUI_IDLE_EXIT", "30"))
LAST_HIT = [0.0]            # 最近一次 HTTP 请求时刻（0 = 还没人访问过）

# 全局运行状态
SERVER_T0 = time.time()     # 控制台启动时刻：更早的快照/日志属于上一轮，不回显
LOCK = threading.Lock()
STATE = {"running": False, "proc": None, "started": 0.0, "cmd": "",
         "project": ""}
SUBSCRIBERS = []            # 每个 SSE 连接一个 queue
HISTORY = []                # 已产生的行（新连接回放最近 N 行）


NODE_PREFIXES = ("prepare", "audit", "plan", "health", "init", "scan",
                 "fit", "check", "decide", "qa", "save", "route", "ckpt")


def _event_of(line: str) -> str:
    """把一行日志归类成 SSE 事件名，前端据此分流到不同栏。

    只看前缀/标记，不改内容——页面拿到的仍是原始行。
    """
    s = line.lstrip()
    if s.startswith("@@"):
        return "ctrl"
    if "[摘要]" in s:
        return "summary"
    if "[思考]" in s:
        return "think"
    if "[正文]" in s:
        return "out"
    if "[MCP]" in s or "[hspice]" in s:
        return "mcp"
    if s.startswith("["):
        end = s.find("]")
        if 0 < end < 12 and s[1:end].strip() in NODE_PREFIXES:
            return "node"
    return "log"


def _live_log_status(fresh_sec: float = 600.0) -> dict:
    """最新日志的状态：阶段、行数、最后修改、是否新鲜。

    外部启动的 agent（命令行）不归 STATE 管，只能从日志判断是否在跑。
    ⚠️ 阈值必须覆盖单次 LLM 调用：plan/decide 的推理可能 2–5 分钟不写日志，
    取 600 留余量（config.llm.timeout_s=300）。
    """
    path = FOLLOW.get("path")
    if not path:
        logs = sorted(glob.glob(str(MOD / "*.log")),
                      key=os.path.getmtime, reverse=True)
        path = logs[0] if logs else None
    out = {"log": None, "rows": 0, "age": None, "stage": None,
           "fresh": False, "mtime": 0.0}
    if not path or not os.path.exists(path):
        return out
    out["log"] = os.path.basename(path)
    try:
        out["mtime"] = os.path.getmtime(path)
    except OSError:
        return out
    out["age"] = round(max(0.0, time.time() - out["mtime"]), 1)
    out["fresh"] = out["age"] <= fresh_sec
    rows, stage = 0, None
    sw_suggest = sw_readback = None
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                rows += 1
                s = line.lstrip()
                if s.startswith("["):
                    end = s.find("]")
                    if 0 < end < 14 and s[1:end].strip() in NODE_PREFIXES:
                        stage = s[1:end].strip()
                # 开关状态：页面刷新/SSE 错过历史时，从日志里恢复最近一次
                # 「开关建议 / 应用后回读」（中英文日志都认）。
                m = (re.search(r"(?:开关建议|Switch suggestions|switch recommendations)"
                               r"[：:]\s*(\{.*\})\s*$", line)
                     or re.search(r"(?:开关（应用后回读）|switches \(readback after apply\))"
                                  r"=\s*(\{.*\})\s*$", line))
                if m:
                    try:
                        val = ast.literal_eval(m.group(1))
                        if isinstance(val, dict):
                            if "回读" in line or "readback" in line:
                                sw_readback = val
                            else:
                                sw_suggest = val
                    except (ValueError, SyntaxError):
                        pass
    except Exception:
        pass
    out["rows"], out["stage"] = rows, stage
    # 只恢复「本次控制台启动之后」写下的开关状态：重启控制台后旧日志里的
    # 上一轮开关不应被当成当前状态显示（新 run 的开关由卡默认值 + LLM 重新决定）。
    out["switches"] = ((sw_readback or sw_suggest)
                       if out["mtime"] >= SERVER_T0 else None)
    return out


def _journal_summary(rec: dict) -> dict | None:
    """把 journal 事件压成一行可读摘要；llm 事件跳过。

    本地后端（HSPICE）没有 mcp_calls 文件，只能读 journal。journal 里
    llm 事件的 thinking/output 已经在「思考/输出」栏逐段显示，再塞进
    节点栏只会变成一大坨 JSON（2026-12-19 实测：满屏 `? → {"type":"llm"…}`）。
    """
    typ = rec.get("type") or rec.get("typ") or "event"
    if typ == "llm":
        return None
    if typ == "check":
        parts = []
        for k, fmt in (("stage", "stage={}"), ("loop", "loop={}")):
            if rec.get(k) is not None:
                parts.append(fmt.format(rec[k]))
        for k in ("best", "err"):
            v = rec.get(k)
            if isinstance(v, (int, float)):
                parts.append(f"{k}={v:.4f}")
        return {"tool": "check", "result": " ".join(parts) or "-"}
    if typ == "safe":
        return {"tool": "safe",
                "result": f"{rec.get('where') or '-'} stage={rec.get('stage')}"}
    if typ == "plan_submit":
        p = rec.get("plan") or {}
        return {"tool": "plan_submit",
                "result": (f"features={len(p.get('features') or [])} "
                           f"bounds={len(p.get('param_bounds') or [])} "
                           f"stages={len(p.get('stage_order') or [])}")}
    small = {k: v for k, v in rec.items()
             if k not in ("type", "typ", "ts", "seq", "thinking", "output")}
    return {"tool": typ,
            "result": json.dumps(small, ensure_ascii=False)[:200]}


def _mcp_records(limit: int = 120) -> dict:
    """最近的调用记录：优先 mcp_calls（真 MCP 调用），其次 journal 摘要。"""
    proj = _current_project()
    path = None
    if proj:
        for cand in (CKPT / f"mcp_calls_{proj}.jsonl",
                     CKPT / f"journal_{proj}.jsonl"):
            if cand.exists():
                path = str(cand)
                break
    if not path:
        files = (glob.glob(str(CKPT / "mcp_calls_*.jsonl"))
                 + glob.glob(str(CKPT / "journal_*.jsonl")))
        if not files:
            return {"project": None, "items": [], "total": 0}
        path = max(files, key=os.path.getmtime)
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 400_000))
            lines = f.read().decode("utf-8", errors="replace").splitlines()
    except OSError:
        return {"project": None, "items": [], "total": 0}
    is_journal = os.path.basename(path).startswith("journal_")
    items = []
    for line in lines[-limit:]:
        try:
            rec = json.loads(line)
        except Exception:
            continue          # seek 到中间时首行可能不完整
        if is_journal:
            sm = _journal_summary(rec)
            if sm is None:
                continue
            items.append({"ts": rec.get("ts"), "tool": sm["tool"],
                          "status": "ok", "elapsed_s": None,
                          "result": sm["result"]})
            continue
        items.append({
            "ts": rec.get("ts"), "tool": rec.get("tool") or "?",
            "status": rec.get("status") or "ok",
            "elapsed_s": rec.get("elapsed_s"),
            "result": str(rec.get("result") or "")[:300],
        })
    proj = (os.path.basename(path)
            .replace("journal_", "").replace("mcp_calls_", "")
            .replace(".jsonl", ""))
    return {"project": proj, "items": items, "total": len(items)}


def broadcast(line: str):
    HISTORY.append(line)
    if len(HISTORY) > 50000:
        del HISTORY[:20000]
    for q in list(SUBSCRIBERS):
        try:
            q.put_nowait(line)
        except Exception:
            pass


def idle_watch():
    """页面全部关闭（SSE 无连接）且长时间无请求 → 自动退出。

    只有在被访问过之后才生效：刚启动、浏览器还没打开时不会自灭。
    agent 运行中不退——关页面不等于停任务，跑完退出判定会自然恢复。
    """
    while True:
        time.sleep(5)
        if IDLE_EXIT <= 0 or not LAST_HIT[0]:
            continue
        if SUBSCRIBERS or STATE["running"]:
            continue
        if time.time() - LAST_HIT[0] > IDLE_EXIT:
            try:
                sys.stdout.flush()
            except Exception:
                pass
            os._exit(0)


def _end_marker(project: str) -> Path:
    return CKPT / f"_run_ended_{project or 'unknown'}.json"


def tail_agent_log(path, proc, project: str = ""):
    """tail agent 直接写入的日志文件并广播（前端关闭/控制台重启都不丢）。

    为什么不用 stdout 管道：管道随控制台进程一起关闭，agent 下一次 print
    就会因管道断开而崩溃（2026-12-19 实测：重启控制台杀掉正在跑的 agent）。
    改为子进程把 stdout 重定向到日志文件，控制台只负责 tail——
    控制台重启后 agent 继续运行，新控制台可经 /status 识别为 external。

    退出时写结束标记：/status 用它区分「刚跑完/crash」和「日志新鲜但仍在跑」。
    """
    f = None
    pending = ""
    try:
        for _ in range(50):            # 等文件创建
            if path.exists():
                break
            time.sleep(0.1)
        f = open(path, "r", encoding="utf-8", errors="replace")
        while True:
            chunk = f.read()
            if chunk:
                pending += chunk
                while "\n" in pending:
                    line, pending = pending.split("\n", 1)
                    broadcast(line.rstrip("\r"))
                continue
            if proc.poll() is not None:
                time.sleep(0.1)        # 给 OS/缓冲区一个落盘窗口
                chunk = f.read()
                if chunk:
                    continue
                if pending:
                    broadcast(pending.rstrip("\r"))
                    pending = ""
                break
            time.sleep(0.2)
    finally:
        if f:
            try:
                f.close()
            except OSError:
                pass
        with LOCK:
            STATE["running"] = False
            STATE["proc"] = None
        try:
            _end_marker(project).write_text(
                json.dumps({"ts": time.time(), "returncode": proc.returncode}),
                encoding="utf-8")
        except OSError:
            pass
        broadcast(f"@@EXIT@@ returncode={proc.returncode}  elapsed={time.time()-STATE['started']:.1f}s")


# ── 日志跟随（外部 CLI 启动的 agent 也能在前端看）──────────────
FOLLOW = {"path": None, "thread": None, "stop": False}


def follow_log(path: str):
    """tail 文件：启动时先回放末尾一段，之后只广播新增行；文件被截断/替换时重开。"""
    FOLLOW["stop"] = False
    f = None
    try:
        f = open(path, "r", encoding="utf-8", errors="replace")
        try:
            f.seek(0, os.SEEK_END)
            _end = f.tell()
            f.seek(max(0, _end - 400_000))   # 约 400KB ≈ 数千行
            f.readline()                     # 丢弃可能不完整的半行
            for _raw in f:
                broadcast(_raw.rstrip("\r\n"))
        except OSError:
            f.seek(0)
        pending = ""
        while not FOLLOW["stop"]:
            chunk = f.read()
            if chunk:
                pending += chunk
                while "\n" in pending:
                    line, pending = pending.split("\n", 1)
                    broadcast(line.rstrip("\r"))
                continue
            time.sleep(0.4)
            try:
                if os.path.getsize(path) < f.tell():   # 日志被截断/重建
                    f.close()
                    HISTORY.clear()
                    broadcast("@@RESET@@")
                    f = open(path, "r", encoding="utf-8", errors="replace")
            except OSError:
                pass
    except Exception as e:
        broadcast(f"@@FOLLOW_ERR@@ {e}")
    finally:
        try:
            if f:
                f.close()
        except Exception:
            pass


def _current_project():
    """从当前跟随的日志推断工程名。

    依次尝试：日志内容（新建工程/工程已打开）→ 日志文件名 → 最新 _live 快照。
    """
    st = _live_log_status()
    log = st.get("log") or ""
    if log:
        try:
            txt = (MOD / log).read_text(encoding="utf-8", errors="ignore")
            hits = re.findall(r"新建工程：([A-Za-z0-9_.-]+)", txt)
            if hits:
                return hits[-1]
            m2 = re.search(r"工程已打开：([A-Za-z0-9_.-]+)", txt)
            if m2:
                return m2.group(1)
            m3 = re.findall(r"MeqlabProjects/([A-Za-z0-9_.-]+)/user", txt)
            if m3:
                return m3[-1]
            # 本地后端：--project 直接出现在日志头？无则回退文件名
            m4 = re.search(r"--project\s+([A-Za-z0-9_.-]+)", txt)
            if m4:
                return m4.group(1)
        except Exception:
            pass
    m = re.match(r"^_run_(.+)\.log$", log)
    if m:
        return m.group(1)
    fs = sorted(glob.glob(str(CKPT / "_live_*.json")), key=os.path.getmtime)
    if fs:
        m = re.match(r"^_live_(.+)\.json$", os.path.basename(fs[-1]))
        if m:
            return m.group(1)
    return None


def _apply_exclude(d: dict) -> dict:
    """按环境变量 WEBUI_EXCLUDE（逗号分隔）剔除指定页，并重算聚合误差。

    演示时用：WEBUI_EXCLUDE=Id_Vg@vds=1 只看其余页。
    只影响前端显示，不改 state / 日志。
    """
    ex = [x.strip() for x in os.environ.get("WEBUI_EXCLUDE", "").split(",") if x.strip()]
    per = d.get("per_page") or {}
    if not ex or not per:
        return d
    kept = {k: v for k, v in per.items()
            if not any(k == x or k.startswith(x + "@") for x in ex)}
    if len(kept) == len(per):
        return d
    d = dict(d)
    d["_excluded"] = [k for k in per if k not in kept]
    d["per_page"] = kept
    if kept:
        d["err"] = sum(kept.values()) / len(kept)
    return d


def load_form() -> dict:
    """上次 /run 提交的表单（数据路径等），用于页面预填。"""
    try:
        return json.loads(FORM_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_form(body: dict) -> None:
    try:
        FORM_FILE.parent.mkdir(parents=True, exist_ok=True)
        FORM_FILE.write_text(json.dumps(
            {k: str(body.get(k) or "") for k in ("project", "data", "model_card")},
            ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        pass


def _since_start(paths):
    """只保留控制台本次启动之后写入的快照（上一轮留下的不回显）。"""
    out = []
    for p in paths:
        try:
            if os.path.getmtime(p) >= SERVER_T0:
                out.append(p)
        except OSError:
            pass
    return out


def latest_params():
    """优先读当前工程的实时/计划快照；匹配不到不拿别的工程的旧快照凑数。"""
    proj = _current_project()
    if proj:
        lives = _since_start(sorted(glob.glob(str(CKPT / f"_live_*{proj}*.json")),
                                    key=os.path.getmtime))
        snap = _since_start(sorted(glob.glob(str(CKPT / f"agent_*{proj}*_params.json")),
                                   key=os.path.getmtime))
        plans = _since_start(sorted(glob.glob(str(CKPT / f"_plan_*{proj}*.json")),
                                    key=os.path.getmtime))
        cands = []
        if lives:
            cands.append((os.path.getmtime(lives[-1]), "live", lives[-1]))
        if plans:
            cands.append((os.path.getmtime(plans[-1]), "plan", plans[-1]))
        if snap:
            cands.append((os.path.getmtime(snap[-1]), "snap", snap[-1]))
        if cands:
            def _load(path):
                d = json.load(open(path, encoding="utf-8"))
                d["_file"] = Path(path).name
                return d
            by_kind = {k: p for _, k, p in cands}
            # 1) _live 已有模型侧特征值（check 已跑）→ 用它。
            if "live" in by_kind:
                try:
                    d = _load(by_kind["live"])
                    if d.get("feature_values"):
                        return _apply_exclude(d)
                except Exception:
                    pass
            # 2) 否则用 plan 快照：特征定义 + 数据侧值（check 前也能显示）。
            if "plan" in by_kind:
                try:
                    d = _load(by_kind["plan"])
                    d.setdefault("_note", "计划已生成（等待 check 数值）")
                    return _apply_exclude(d)
                except Exception:
                    pass
            try:
                _, kind, path = max(cands)
                d = _load(path)
                if kind == "plan":
                    d.setdefault("_note", "计划已生成（等待 check 数值）")
                return _apply_exclude(d)
            except Exception as e:
                return {"_error": str(e)}
        # 本次会话还没有快照：返回空（前端显示 —），不回显上一轮的数。
        return {}
    live = _since_start(sorted(glob.glob(str(CKPT / "_live_*.json")),
                               key=os.path.getmtime))
    snap = _since_start(sorted(glob.glob(str(CKPT / "agent_*_params.json")),
                               key=os.path.getmtime))
    f = None
    if live and (not snap or os.path.getmtime(live[-1]) >= os.path.getmtime(snap[-1])):
        f = live[-1]
    elif snap:
        f = snap[-1]
    if not f:
        return {}
    try:
        d = json.load(open(f, encoding="utf-8"))
        d["_file"] = Path(f).name
        return _apply_exclude(d)
    except Exception as e:
        return {"_error": str(e)}


def clear_live():
    """新开一轮时清掉旧的 live 快照，避免状态栏残留上一轮的数。"""
    for p in glob.glob(str(CKPT / "_live_*.json")):
        try:
            os.remove(p)
        except OSError:
            pass


def _build_run_cmd(body: dict) -> tuple[list, str]:
    """构造 agent 命令：本地 HSPICE 后端（可选 --dry）。返回 (cmd, 错误)。"""
    project = str(body.get("project") or "run").strip()
    data = str(body.get("data") or "").strip()
    if not data:
        return [], _t("需要数据路径（--data）", "data path required (--data)")
    model_card = str(body.get("model_card") or "").strip()
    if not model_card and DEFAULT_CARD.exists():
        model_card = str(DEFAULT_CARD)
    if not model_card:
        return [], _t("需要模型卡（--model-card）", "model card required (--model-card)")
    cmd = [str(PY), "-u", str(AGENT), "--project", project, "--data", data,
           "--backend", "hspice", "--model-card", model_card]
    if body.get("dry"):
        cmd.append("--dry")
    return cmd, ""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        # 禁缓存：浏览器对无缓存头的 GET 会做启发式缓存，轮询会一直拿旧响应。
        self.send_header("Cache-Control", "no-store, max-age=0")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        LAST_HIT[0] = time.time()
        if self.path in ("/", "/index.html"):
            _idx = INDEX_EN if (UI_LANG == "en" and INDEX_EN.exists()) else INDEX
            body = _idx.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/config":
            # 页面预填：AGENTIC_GAN_DATA > 上次提交的路径 > 随包演示数据。
            f = load_form()
            _demo = (MOD.parent.parent / "demo" / "data"
                     / "demo_asm_hemt_IV.pms")
            self._json({"data": os.environ.get("AGENTIC_GAN_DATA", "").strip()
                                or f.get("data")
                                or (str(_demo) if _demo.exists() else ""),
                        "project": f.get("project") or "run"})
            return

        if self.path.startswith("/mcp"):
            self._json(_mcp_records())
            return

        if self.path == "/state":
            self._json(latest_params())
            return

        if self.path == "/control":
            f = CKPT / "_control.json"
            try:
                self._json(json.loads(f.read_text(encoding="utf-8")) if f.exists() else {})
            except Exception as e:
                self._json({"error": str(e)})
            return

        if self.path == "/status":
            ext = _live_log_status()
            # 外部启动的 agent（命令行）也视为运行中：以日志最近修改时间为准。
            # 但控制台启动之前写的日志属于上一轮，不算「运行中」。
            # 控制台自己启动的运行退出后会写结束标记（见 pump）——标记晚于
            # 日志最后修改即视为已结束，避免 crash 后侧栏假装运行中 10 分钟。
            _proj = STATE.get("project") or ""
            _log = ext.get("log") or ""       # 全新包还没有任何日志时是 None
            if not _proj and _log.startswith("_run_"):
                _proj = _log[len("_run_"):-len(".log")]
            _mk_ts = 0.0
            if _proj:
                try:
                    _mk_ts = float(json.loads(
                        _end_marker(_proj).read_text(encoding="utf-8")
                    ).get("ts") or 0)
                except Exception:
                    _mk_ts = 0.0
            ext_run = bool(ext["fresh"] and ext["mtime"] >= SERVER_T0
                           and not (_mk_ts and _mk_ts >= ext["mtime"]))
            running = bool(STATE["running"] or ext_run)
            self._json({"running": running, "lang": UI_LANG,
                        "cmd": STATE["cmd"],
                        "elapsed": round(time.time() - STATE["started"], 1) if STATE["running"] else 0,
                        "follow": os.path.basename(FOLLOW["path"]) if FOLLOW.get("path") else None,
                        "external": bool(ext_run and not STATE["running"]),
                        "stage": ext["stage"], "rows": ext["rows"],
                        "age": ext["age"], "log": ext["log"],
                        "switches": ext.get("switches")})
            return

        if self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            q = queue.Queue()
            SUBSCRIBERS.append(q)
            try:
                # 新连接回放有界历史：刷新页面后三栏不再空白；
                # 完整历史仍由「跟随 CLI 日志」按钮提供（400KB）。
                try:
                    _hist = list(HISTORY[-2000:])
                    if _hist:
                        self._sse("@@RESET@@")
                        for _line in _hist:
                            self._sse(_line)
                except Exception:
                    pass
                while True:
                    try:
                        line = q.get(timeout=15)
                        self._sse(line)
                    except queue.Empty:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError,
                    ConnectionAbortedError, OSError):
                pass
            finally:
                if q in SUBSCRIBERS:
                    SUBSCRIBERS.remove(q)
            return

        self._json({"error": "not found"}, 404)

    def _sse(self, line: str):
        ev = _event_of(line)
        payload = line.replace("\n", "\\n").encode("utf-8")
        self.wfile.write(b"event: " + ev.encode("ascii") + b"\ndata: " + payload + b"\n\n")
        self.wfile.flush()

    def do_POST(self):
        LAST_HIT[0] = time.time()
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}") if n else {}

        if self.path == "/control":
            act = str(body.get("action") or "").strip()
            f = CKPT / "_control.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            if act == "clear":
                try:
                    f.unlink()
                except OSError:
                    pass
                broadcast(_t("@@CONTROL@@ 已清除", "@@CONTROL@@ cleared"))
                self._json({"ok": True, "action": "clear"})
                return
            if act not in ("pause", "stop_best"):
                self._json({"error": _t("action 必须是 pause / stop_best / clear",
                                        "action must be pause / stop_best / clear")}, 400)
                return
            f.write_text(json.dumps({"action": act, "ts": time.time()},
                                    ensure_ascii=False), encoding="utf-8")
            broadcast(f"@@CONTROL@@ {act}")
            self._json({"ok": True, "action": act})
            return

        if self.path == "/follow":
            path = body.get("path") or ""
            if not path:
                logs = sorted(glob.glob(str(MOD / "*.log")),
                              key=os.path.getmtime)
                path = logs[-1] if logs else ""
            if path and not os.path.isabs(path):
                path = str(MOD / path)
            if not path or not os.path.exists(path):
                self._json({"error": _t("日志不存在", "log not found")}, 404)
                return
            FOLLOW["stop"] = True
            old = FOLLOW.get("thread")
            if old:
                old.join(timeout=2)
            FOLLOW["path"] = path
            FOLLOW["thread"] = threading.Thread(
                target=follow_log, args=(path,), daemon=True)
            FOLLOW["thread"].start()
            broadcast(f"@@FOLLOW@@ {os.path.basename(path)}")
            self._json({"ok": True, "path": path})
            return

        if self.path == "/unfollow":
            FOLLOW["stop"] = True
            FOLLOW["path"] = None
            broadcast("@@UNFOLLOW@@")
            self._json({"ok": True})
            return

        if self.path == "/run":
            with LOCK:
                if STATE["running"]:
                    self._json({"error": _t("已在运行", "already running")}, 409)
                    return
                cmd, err = _build_run_cmd(body)
                if err:
                    self._json({"error": err}, 400)
                    return
                project = str(body.get("project") or "run").strip()
                env = dict(os.environ, AGENTIC_GAN_VERBOSE="1", PYTHONIOENCODING="utf-8")
                HISTORY.clear()
                clear_live()             # 新开一轮：清掉上一轮的实时快照
                try:                     # 清掉上一轮的结束标记
                    _end_marker(project).unlink()
                except OSError:
                    pass
                broadcast("@@RESET@@")
                logpath = MOD / f"_run_{project}.log"
                # agent 直接写日志文件（不用 stdout 管道）：控制台重启/关闭
                # 不再影响正在跑的 agent；控制台只 tail 文件并广播。
                _logf = open(logpath, "w", encoding="utf-8", errors="replace")
                try:
                    # CREATE_NO_WINDOW：server 以 pythonw（无控制台）运行时，
                    # console 子进程默认会弹黑窗口；显式禁止。
                    _flags = (getattr(subprocess, "CREATE_NO_WINDOW", 0)
                              if os.name == "nt" else 0)
                    proc = subprocess.Popen(
                        cmd, cwd=str(MOD), stdout=_logf,
                        stderr=subprocess.STDOUT, env=env, bufsize=0,
                        creationflags=_flags)
                finally:
                    # 子进程已持有文件句柄，父进程关闭自己的副本即可
                    try:
                        _logf.close()
                    except OSError:
                        pass
                STATE.update(running=True, proc=proc, started=time.time(),
                             cmd=" ".join(cmd[3:]), project=project)
                save_form(body)          # 下次打开页面预填同一数据路径
                threading.Thread(target=tail_agent_log,
                                 args=(logpath, proc, project),
                                 daemon=True).start()
            broadcast(f"@@START@@ {' '.join(cmd[3:])}")
            self._json({"ok": True, "cmd": STATE["cmd"]})
            return

        if self.path == "/stop":
            with LOCK:
                p = STATE["proc"]
                if p and p.poll() is None:
                    p.terminate()
                    try:
                        p.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        p.kill()
                    STATE["running"] = False
                    STATE["proc"] = None
                    broadcast(_t("@@STOP@@ 已终止", "@@STOP@@ terminated"))
                    self._json({"ok": True})
                    return
            self._json({"ok": False,
                        "msg": _t("没有运行中的任务", "no running task")})
            return

        self._json({"error": "not found"}, 404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    threading.Thread(target=idle_watch, daemon=True).start()
    print(f"AgenticDevice-GaN 控制台 → http://127.0.0.1:{a.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()