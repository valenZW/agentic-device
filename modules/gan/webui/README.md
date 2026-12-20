# webui/

> [English](README.en.md) | 中文（简体）


AgenticDevice-GaN 轻量 Web 控制台（零第三方依赖，标准库实现）。

## 启动

语言选择（界面 / agent 提示词 / 日志三者统一）：

```bat
run.bat             :: 中文（默认），端口 8090
run.bat 8090 en     :: 英文
```

或直接启动 server 并设置环境变量：

```bash
AGENTIC_GAN_PROMPT_LANG=en python modules/gan/webui/server.py
```

```bash
python modules/gan/webui/server.py            # http://127.0.0.1:8090
python modules/gan/webui/server.py --port 8091
```

控制台随页面自动退出：所有页面关闭约 30 秒后服务自动停止（agent 运行中不退出）。
下次启动必然拿到新选择的语言，不会残留后台实例。环境变量 `WEBUI_IDLE_EXIT`
可调秒数，`0` 表示常驻。

## 功能

| 接口 | 说明 |
|---|---|
| `/` | 控制台页面（节点进度、分页误差、参数、日志流） |
| `/run` | 启动 agent（HSPICE 后端；可传 project / data / model_card / dry） |
| `/stop` | 终止本控制台启动的 agent |
| `/follow` | 跟随外部命令行启动的日志文件（不带路径 = 最新日志） |
| `/stream` | SSE 实时日志（`event:` 分类：node/think/out/summary/mcp/log） |
| `/config` | 页面预填：数据路径（`AGENTIC_GAN_DATA` 优先，其次上次提交的路径） |
| `/state` | 最新 checkpoint 状态快照（stage / err / per_page / domain_errors …） |
| `/status` | 运行状态（含外部 CLI 启动的 agent，按日志新鲜度判断） |
| `/mcp` | 最近调用记录（优先 `journal_<proj>.jsonl`） |
| `/control` | 控制标记（pause / stop_best / clear，供 agent 轮询） |

## 数据来源

- 日志：`modules/gan/*.log`（控制台启动时写 `_run_<project>.log`）；
- 快照：`modules/checkpoints/`（`_live_*.json`、`_plan_*.json`、
  `agent_*_params.json`、`journal_<proj>.jsonl`）；
- 环境变量 `WEBUI_EXCLUDE`：逗号分隔页名，仅在页面上剔除（不改数据）。

## 说明

- 与后端解耦：只读日志与 checkpoint，HSPICE（默认）/ MeQLab（可选）两种后端的运行都可显示；
- 外部 CLI 启动的 agent：点「跟随日志」或 `POST /follow` 即可实时查看。