# 输入数据格式说明（不含基准数据）

> [English](DATA-FORMAT.en.md) | 中文（简体）


本仓库不附带任何基准数据。以下说明 Agent 期望的输入格式，便于用自备数据或
合成数据复现流程。

## 1. 测量数据 `.pms`（Primarius/MeQLab Sweep Data）

文本文件，若干数据组。每个组以花括号行开头：

```
// Primarius Technologies Co., Ltd.
// Sweep Data
{group=MOS_Id_Vds_Vgs,y=(Id),x=Vds,p=Vgs(-3.0,-2.0,-1.0,0,1.0,2.0),condition=(vbs=0.00000),device=(type=Mosfet,polarity=NMOS,t=25.0,w=200.0,nf=6.0,l=0.25)}
0.0	...
```

字段：

| 字段 | 含义 |
|---|---|
| `group` | 数据组名（例如 `MOS_Id_Vds_Vgs`、`spar_mos_swfreq_vgs_vds`、`Cds`、`pulse_wave`） |
| `y` | 输出列（可多列，例如 S 参数的 `s11r,s11i,...,s22i`） |
| `x` | 扫描轴（`Vds` / `Vgs` / `freq` / `Time`） |
| `p` | 曲线参数（例如 `Vgs(-3.0,...,2.0)` 表示每个 Vgs 一条曲线） |
| `condition` | 组条件（`vgs`/`vds`/`vb`/`vs`） |
| `device` | 器件尺寸与温度（`w,l,nf,t`；单位 μm / ℃），Agent 用它与 SUBCKT 实例对齐 |

各域典型结构：

| 域 | group | y | x | p |
|---|---|---|---|---|
| IV 输出 | `MOS_Id_Vds_Vgs` | `Id` | `Vds` | `Vgs(...)` |
| IV 转移 | `MOS_Id_Vgs_Vds`（每组一个 Vds） | `Id` | `Vgs` | `NoP` |
| IG | `MOS_Igs_Vgs` | `Igs` | `Vgs` | `NoP` |
| CV | `Cds` / `Cgd` / `Cgs` | 同名电容 | `Vds` | `Vgs(...)` |
| S 参数 | `spar_mos_swfreq_vgs_vds` | `s11r,s11i,…,s22i` | `freq` | `NoP` |
| Pulse | `pulse_wave` | `Id,vdq,vgq` | `Time` | `NoP` |

## 2. 模型卡 `.lib`

HSPICE 格式：

```spice
.SUBCKT MYHEMT d0 g0 s0 b0 dt w = 2.0e-4 l = 2.5e-7 nf = 6
xh d0 g0 s0 b0 dt ASMHEMT_INT w=w l=l nf=nf
.model ASMHEMT_INT nmos level=81 version=101.0
+ tnom=25.0 ...（ASM-HEMT 全量参数）
.ENDS
```

- `level=81` / `version=101.0` 必须与 ASM-HEMT Verilog-A 版本匹配；
- 实例尺寸 `w/l/nf` 会在仿真时被数据 `device` 字段覆盖（见项目文档）。

## 3. 环境变量

见仓库根目录 `.env.example`：

| 变量 | 说明 |
|---|---|
| `AGENTIC_GAN_LLM_BASE_URL` | LLM 兼容端点 |
| `AGENTIC_GAN_LLM_API_KEY` | API key（勿提交） |
| `AGENTIC_GAN_LLM_MODEL` | 模型名 |
| `AGENTIC_GAN_MODEL_CARD` | 初始模型卡路径 |
| `AGENTIC_GAN_SOURCE` | 主数据文件路径 |

## 4. 合成数据

如无基准数据，可按上述格式自行构造（物理上自洽的 Id-Vg/Id-Vd/S 参数即可），
Agent 的流程不依赖特定器件。后续仓库将附带一个小型合成示例（`examples/`）。