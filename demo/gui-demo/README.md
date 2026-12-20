# GUI 演示截图

| 文件 | 语言 | 内容 |
|---|---|---|
| `image.png` / `image2.png` | 中文界面 | 中文 agent 运行的主界面与日志 |
| `image_en.png` / `image2_en.png` | 英文界面 | 英文 agent 运行（project `run`）的界面与 planning 日志 |

## 英文版本说明

- 英文截图来自一次英文 agent 运行：`AGENTIC_GAN_PROMPT_LANG=en`、project
  `run`、本地 HSPICE 后端；截图为 planning 阶段。
- 英文 agent 的提示词、决策与日志为英文；个别底层日志字符串可能仍为中文。
- 本地运行英文 agent 需要 `modules/gan/llm.env`（或等价的 LLM key 环境变量）。
  发布包不包含该文件；发布脱敏移出后，新起的 agent 会因无 key 使 plan 失败并
  回退默认阶段表。
- 截图保留原始界面（data 字段为运行时的本机路径，仅作演示）。