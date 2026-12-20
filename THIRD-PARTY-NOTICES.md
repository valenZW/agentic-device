# 第三方组件与许可证说明（THIRD-PARTY NOTICES）

本提交包包含或依赖以下第三方组件。除特别说明外，本包**不修改**这些组件的源码；
完整许可证文本随对应 Python 包安装在 `.venv/Lib/site-packages/<pkg>/` 下。

---

## 1. ASM-HEMT（随包源码）

| 项 | 内容 |
|---|---|
| 组件 | ASM HEMT Model Version 101.0.0 |
| 作者/版权 | Sourabh Khandelwal；Indian Institute of Technology Kanpur；Norwegian University of Science and Technology Trondheim |
| 许可证 | **Educational Community License, Version 2.0（ECL-2.0）** |
| 随包文件 | `tools/vendor/asmhemt.va`、`LICENSES/ASM-HEMT-LICENSE.txt` |
| 用途 | 模型参数定义域/范围校验（`tools/check_card_ranges.py`）；参数知识库的方程/机制参考 |
| 许可链接 | <http://opensource.org/licenses/ECL-2.0> |

`tools/vendor/asmhemt.va` 保留了原始版权头、作者联系方式与 ECL-2.0 声明；
`LICENSES/ASM-HEMT-LICENSE.txt` 为原始许可文件副本。使用该源码需遵守 ECL-2.0；
本包不对其提供任何担保。

---

## 2. MeQLab / Primarius（不分发）

| 项 | 内容 |
|---|---|
| 组件 | 概伦电子 MeQLab（含 ASM-HEMT level=81 模型、`pmms` 建模服务与 gRPC 接口） |
| 许可证 | 商业许可（proprietary） |
| 是否随包 | **否** |
| 交互方式 | Agent 通过 MCP 调用 `pmms`（本机 stdio 直连或 SSE 代理） |

本包不包含 MeQLab 的二进制、安装包、许可证文件或厂商 proto 生成的 gRPC stub。
使用者需自行从概伦电子获得 MeQLab 及相应许可，并遵守其许可协议。

---

## 3. Python 运行时依赖

以下为 `requirements.txt` 中的直接依赖及其许可证（以各项目官方声明为准）：

| 包 | 版本（开发环境） | 许可证 | 用途 |
|---|---|---|---|
| `langgraph` | 1.2.14 | MIT | Agent 图编排、checkpoint、Runtime |
| `langgraph-checkpoint` | 4.2.0 | MIT | `InMemorySaver` |
| `langchain-core` | 1.6.7 | MIT | 消息、提示词、输出解析、工具抽象 |
| `langchain-anthropic` | 1.7.5 | MIT | Anthropic 兼容 ChatModel |
| `anthropic` | 1.12.1 | MIT | Anthropic Python SDK |
| `mcp` | 1.30.0 | MIT | MCP 客户端（stdio / SSE） |
| `grpcio` | 1.85.1 | Apache-2.0 | 可选：instance_guard 的 2010 直连探测 |
| `protobuf` | 7.36.2 | BSD-3-Clause | 可选：同上（gRPC 运行时） |

传递依赖（由 pip 解析；完整版本见 `requirements-lock.txt`）包括但不限于：
`pydantic`（MIT）、`httpx`（BSD-3-Clause）、`anyio`（MIT）、`certifi`（MPL-2.0）、
`urllib3`（MIT）、`typing_extensions`（PSF-2.0）、`PyYAML`（MIT）、
`jsonschema`（MIT）、`langsmith`（MIT）、`orjson`（Apache-2.0/MIT）、
`requests`（Apache-2.0）、`uvicorn`（BSD-3-Clause）、`starlette`（BSD-3-Clause）、
`sse-starlette`（BSD-3-Clause）、`websockets`（BSD-3-Clause）。
各包的完整许可证文本位于安装目录的 `*.dist-info/LICENSE*` 或包内 `LICENSE` 文件。

> `requirements-lock.txt` 是开发机的完整 `pip freeze`，可能包含未在本包核心流程中
> 使用的开发/实验包（如 `deepagents`、`langchain-google-genai`、`google-genai`、
> `pypdf`、`pywin32`）。它们不随源码分发，仅作为环境复现记录。

---

## 4. 数据与设计套件（不分发）

| 项 | 说明 |
|---|---|
| 基准数据 | 原始 `.pms` 数据未随本包分发；请自备 |
| Cree / Wolfspeed 设计套件 | 未分发；相关数据由使用者在获得授权的 ADS 环境中自行导出 |
| 验证数据 | 开发期自建数据，不随包分发 |

数据的使用受原始数据提供方许可约束。

---

## 5. 本包代码

本包 `agent/`、`tools/`、`docs/` 下的原创代码与文档由参赛队编写。除 ASM-HEMT
源码（ECL-2.0）与上述依赖外，未内嵌其他第三方源码。若赛方要求，可在最终提交时
补充本队选择的代码许可证声明。
