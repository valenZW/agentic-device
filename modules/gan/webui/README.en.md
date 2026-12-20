# webui/

> English | [中文（简体）](README.md)


AgenticDevice-GaN lightweight Web console (zero third-party dependencies, implemented with the standard library).

## Startup

Language selection (UI, agent prompts and logs switch together):

```bat
run.bat             :: Chinese (default), port 8090
run.bat 8090 en     :: English
```

Or start the server directly with an environment variable:

```bash
AGENTIC_GAN_PROMPT_LANG=en python modules/gan/webui/server.py
```

```bash
python modules/gan/webui/server.py            # http://127.0.0.1:8090
python modules/gan/webui/server.py --port 8091
```

The console stops itself ~30 s after every page is closed (it stays up while an
agent is running), so the next launch always starts in the newly chosen language
with no leftover background instance. `WEBUI_IDLE_EXIT` adjusts the delay
(`0` disables it).

## Features

| Endpoint | Description |
|---|---|
| `/` | Console page (node progress, pagination error, parameters, log stream) |
| `/run` | Start the agent (HSPICE backend; accepts project / data / model_card / dry) |
| `/stop` | Terminate the agent started by this console |
| `/follow` | Follow the log file of an agent started from an external command line (no path = latest log) |
| `/stream` | SSE real-time logs (`event:` categories: node/think/out/summary/mcp/log) |
| `/config` | Form prefill: data path (`AGENTIC_GAN_DATA` wins, else the last submitted path) |
| `/state` | Latest checkpoint state snapshot (stage / err / per_page / domain_errors …) |
| `/status` | Running status (including agents started from an external CLI, determined by log freshness) |
| `/mcp` | Recent call records (prefers `journal_<proj>.jsonl`) |
| `/control` | Control flags (pause / stop_best / clear, polled by the agent) |

## Data Sources

- Logs: `modules/gan/*.log` (writes `_run_<project>.log` when started by the console);
- Snapshots: `modules/checkpoints/` (`_live_*.json`, `_plan_*.json`,
  `agent_*_params.json`, `journal_<proj>.jsonl`);
- Environment variable `WEBUI_EXCLUDE`: comma-separated page names, excluded only on the page (does not modify data).

## Notes

- Decoupled from the backend: only reads logs and checkpoints, so runs on both the HSPICE (default) and MeQLab (optional) backends can be displayed;
- Agents started from an external CLI: click "Follow Log" or `POST /follow` to view them in real time.
