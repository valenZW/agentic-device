# tools/

> [English](README.en.md) | 中文（简体）


开源版定位为**HSPICE 后端**，工具链不依赖 MeQLab（2026-12-18 移除
MeQLab 专属脚本 `instance_guard.py` / `vm_shape.py` / `vm_vec.py`）。

## 通用运维

| 文件 | 用途 |
|---|---|
| `check_card_ranges.py` | 按 ASM-HEMT 参数定义域校验模型卡（HSPICE 越界会直接 FATAL，建议前置） |
| `make_resume.py` | 从运行断点生成 `AGENTIC_GAN_INIT_PARAMS`（带设备指纹） |
| `watchdog.py` | 长任务看护：异常退出自动重启、断点恢复（固定 HSPICE 后端，`--model-card` 必填） |
| `health_check.py` | 环境自检：agent 进程 / 日志停滞 / HSPICE 工具链就绪 |

## HSPICE 专用

| 文件 | 用途 |
|---|---|
| `hspice_smoke.py` | HSPICE 冒烟：license、VA 编译、DC 扫描 |
| `make_default_card.py` | 从 `asmhemt.va` MPR 宏默认值生成基线卡（提参测试用） |
| `exp_cv_hspice.py` | CV 口径实验：批量偏置实例法 vs 基准数据 |
| `exp_sparams_hspice.py` | S 参数口径实验：AC 扫描 + Y→S vs 基准数据 |

## 双语构建（i18n）

| 文件 | 用途 |
|---|---|
| `i18n_build_en.py` | 中文提示词 → 英文（生成 `agentic_pkg/prompts_en.py`）|
| `i18n_build_knowledge.py` | 参数英文 desc → 中文 `desc_zh`（写回 `all.json`）|
| `i18n_build_docs.py` | 中文文档 → `*.en.md`；README 英文主入口 + `README.zh-CN.md` |

启用语言：`AGENTIC_GAN_PROMPT_LANG=zh`（默认）或 `en`。
生成结果请人工审校后随包发布。

## vendor/

| 文件 | 说明 |
|---|---|
| `vendor/asmhemt.va` | ASM-HEMT 源码（ECL-2.0，保留原始版权头） |
| `vendor/card_asm_default.lib` | 由 VA 默认值生成的基线卡 |
| `LICENSES/ASM-HEMT-LICENSE.txt` | ECL-2.0 许可副本 |

## 加入前的脱敏清单

- 所有主机地址、SSH 私钥路径改为配置；
- 删除本地绝对路径（HSPICE 安装目录用 `AGENTIC_GAN_HSPICE_HOME` 覆盖）；
- `vendor/asmhemt.va` 必须保留原版权头与 ECL-2.0 声明。