# modules/gan —— AgenticDevice-GaN

> [English](README.en.md) | 中文（简体）


GaN HEMT 子模块（ASM-HEMT, level=81）：

- 域：IV（id_vd / Id_Vg）· IG · CV · S 参数（到 20–30 GHz）· Pulse I-V
  （HSPICE 后端已实现 IV / CV / S / IG，Pulse 待实现）
- 知识库：ASM-HEMT 参数范围/分组/耦合组/方程摘要
- HSPICE 后端实现说明：`docs/CV-S-BACKEND.md`
- 示例数据：`demo/data/`（自洽合成演示数据）

## 文件

- `agentic_gan.py`：入口（参数解析、后端选择、`main()`）
- `agentic_pkg/`：图节点、执行核心、曲线/知识/提示词等模块
- `backends/hspice/`：HSPICE 后端（IV/CV/S/Ig）
- `config.json`：运行阈值（QA/搜索/护栏等，缺项用代码默认值）
- `knowledge/`：ASM-HEMT 参数分组、方程摘要、亚阈先验

环境变量见仓库根 `.env.example`；LLM 配置放 `modules/gan/llm.env`（不提交）。

## 使用

```bash
python modules/gan/agentic_gan.py --backend hspice     --model-card <card.lib> --data <data.pms>
```
