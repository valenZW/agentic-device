# AgenticDevice

> [English](README.md) | 中文（简体）

> **用于紧凑模型参数提取的 LLM agent**
> 全自动完成半导体器件的紧凑模型参数提取。提参结果相比于原数据的 RMS 误差仅 **1.91%**
> （提参前，ASM 初始卡在原数据的实测 RMS 误差 **23.28%**）。

**仓库状态：GaN 子模块已含源码。** `modules/gan/` 提供 AgenticDevice-GaN 的完整实现；
`core/` 为文档占位（其内容与 GaN 模块重叠，后续统一整理）；`modules/silicon/` 规划中；
实测记录与运行数据不在包内。

---

## 1. 它是什么

AgenticDevice 用 LangGraph 有环状态机组织「数据审计 → 提参规划 → 模型体检 →
初值辨识 → 迭代拟合 → 分页校验 → 决策 → QA → 交付」闭环。器件仿真支持两种后端：

- **HSPICE**（推荐，`--backend hspice`）：IV/CV/S 曲线由本地仿真生成，
  误差在 Python 侧按与 MeQLab 视图同口径的公式计算，不依赖 MeQLab；
- **MeQLab / MCP**（`--backend meqlab`）：经 MCP 完成端到端验证，驱动 MeQLab 完成仿真、
  视图误差输出与 QA（本项目最初基于MeQLab构建，在此致谢MeQLab与概伦电子）。

核心设计把「语义判断」与「数值执行」分离：

| 层 | 职责 |
|---|---|
| LLM（plan / decide） | 依据数据曲线定义特征、目标权重、阶段顺序、护栏 |
| 代码（fit / check / qa …） | 雅可比（J）选参、有界模式搜索、预算与回滚、QA 硬判定 |

所有 LLM 输出都经过代码校验后才落地；校验不通过时回退到确定性规则。

支持的数据域（以 GaN 子模块为例）：IV（`id_vd` / `Id_Vg`）、IG（`Ig_Vg`）、
CV（`Cgs`/`Cgd`/`Cgg`）、S 参数（`sp(Sweep)`，到 20–30 GHz）、Pulse I-V。
HSPICE 后端已实现 IV / CV / S 参数 / IG（Pulse 待实现）。

## 2. 子模块

| 模块 | 目录 | 模型族 | 状态 |
|---|---|---|---|
| **AgenticDevice-GaN** | `modules/gan/` | GaN HEMT · ASM-HEMT (level=81) | ✅ 源码已包含（已完成实测） |
| **AgenticSi** | `modules/silicon/` | Si CMOS · BSIM/PSP | 规划中 |

`core/` 提供器件无关的共享层；`knowledge/` 按模型族组织参数知识。

## 3. 目录结构

```
agentic-device/
├── README.md                 本文件
├── LICENSE                   项目代码许可（Apache-2.0）
├── NOTICE                    项目归属声明
├── LICENSES/                 第三方许可证原文（ASM-HEMT ECL-2.0）
├── THIRD-PARTY-NOTICES.md    第三方组件与许可（ASM-HEMT ECL-2.0 等）
├── requirements.txt          运行依赖
├── requirements-lock.txt     锁定版本
├── .env.example              环境变量模板（复制后填写，勿提交真实 key）
├── core/                     共享框架说明（内容与 gan 模块重叠，后续统一整理）
├── modules/
│   ├── gan/                  AgenticDevice-GaN：agentic_gan.py + agentic_pkg/ + backends/
│   │                         + webui/（Web 控制台）+ config.json + knowledge/
│   └── silicon/              AgenticSi：硅基提参（规划中）
├── knowledge/                按模型族组织的参数知识（gan 的知识随模块提供）
├── docs/
│   ├── ARCHITECTURE.md       系统架构（节点、状态、ABCD 跨域流程）
│   ├── architecture.html     架构可视化
│   ├── CV-S-BACKEND.md       HSPICE 后端的 CV / S 参数实现说明
│   ├── case-gallery/         多组数据提参结果截图与索引
│   └── DATA-FORMAT.md        输入数据格式说明（不含基准数据）
├── tools/                    辅助工具（HSPICE 冒烟/默认卡/口径实验/看护/健康检查；
│                             vendor/asmhemt.va 等，详见 tools/README.md）
├── scripts/                  启动脚本（骨架阶段为占位说明）
├── examples/                 数据格式与演示数据说明（数据位于 demo/data）
├── demo/                     演示数据、结果图与前端截图
└── records/                  不含实测记录
```

## 4. 快速开始

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt    # Windows
# 或 source .venv/bin/activate && pip install -r requirements.txt

cp .env.example modules/gan/llm.env   # 填写 LLM 端点与 key

# 可选后端：
.venv/Scripts/pip install -r requirements-optional.txt   # 可选：MeQLab MCP / hspice-mcp
# 准备模型卡与 .pms 数据（格式见 docs/DATA-FORMAT.md）

# HSPICE 后端（推荐；需自行安装 Synopsys HSPICE；可用 tools/vendor/card_asm_default.lib 做基线卡）
python modules/gan/agentic_gan.py --backend hspice \
    --model-card <card.lib> --data <data.pms>

# 可选：同一 HSPICE 后端经 MCP stdio 子进程运行（需安装 `mcp` 包；
# 批量协议，Verilog-A 编译缓存跨轮复用）
python modules/gan/agentic_gan.py --backend hspice-mcp \
    --model-card <card.lib> --data <data.pms>

# 或 MeQLab 后端（需要可用的 MeQLab 实例，商业软件，本仓库不分发）
python modules/gan/agentic_gan.py --backend meqlab \
    --model-card <card.lib> --data <data.pms>
```

> HSPICE 后端要求用户自行安装 Synopsys HSPICE（`AGENTIC_GAN_HSPICE_HOME` 指向安装目录）
> 与 `tools/vendor/asmhemt.va`（随包提供）；建议 Python 3.12。

## 5. 数据与演示

本仓库**不包含基准/赛题数据**；已提供 `demo/data/` 自洽合成演示数据集，以及
`demo/results/` 中一次完整运行的演示结果。误差给出两套口径：

- **纯 RMS**（RMSE/max|y_data|）：默认标准卡（原样）初始 **23.28%**，提参后 **1.91%**；
- **混合误差** `(RMS+MAX)/2`：初始 **28.92%**，提参后 **3.70%**；
- 逐页误差见 `demo/results/` 图。

数据格式见 `docs/DATA-FORMAT.md`。

## 6. 已知限制

- S 参数 / CV 通道已在重构前的项目中得到验证（基于 MeQLab），
  但尚未在重构后的项目中作为完整运行的搜索目标使用；
- HSPICE 为商业软件，使用者需自备 license；LLM 端点与 key 需自行配置。

## 7. 许可

- 本项目代码：**Apache License 2.0**（见 `LICENSE` 与 `NOTICE`）。
- ASM-HEMT 模型（`tools/vendor/asmhemt.va` 等随包源码）：
  **Educational Community License v2.0**，版权与条款见 `THIRD-PARTY-NOTICES.md`。
- MeQLab / Primarius 为商业软件，不在本仓库分发。

## 8. 致谢

- ASM-HEMT 模型作者 Sourabh Khandelwal 及 IIT Kanpur / NTNU 团队；
