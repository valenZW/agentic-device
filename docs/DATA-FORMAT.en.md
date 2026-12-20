# Input Data Format Description (No Benchmark Data Included)

> English | [中文（简体）](DATA-FORMAT.md)


This repository does not include any benchmark data. The following describes the input format expected by the Agent, to facilitate reproducing the workflow with your own data or synthetic data.

## 1. Measurement Data `.pms` (Primarius/MeQLab Sweep Data)

A text file containing several data groups. Each group begins with a line of curly braces:

```
// Primarius Technologies Co., Ltd.
// Sweep Data
{group=MOS_Id_Vds_Vgs,y=(Id),x=Vds,p=Vgs(-3.0,-2.0,-1.0,0,1.0,2.0),condition=(vbs=0.00000),device=(type=Mosfet,polarity=NMOS,t=25.0,w=200.0,nf=6.0,l=0.25)}
0.0	...
```

Fields:

| Field | Meaning |
|---|---|
| `group` | Data group name (e.g., `MOS_Id_Vds_Vgs`, `spar_mos_swfreq_vgs_vds`, `Cds`, `pulse_wave`) |
| `y` | Output column(s) (may be multiple columns, e.g., S-parameters `s11r,s11i,...,s22i`) |
| `x` | Sweep axis (`Vds` / `Vgs` / `freq` / `Time`) |
| `p` | Curve parameter (e.g., `Vgs(-3.0,...,2.0)` means one curve per Vgs) |
| `condition` | Group condition (`vgs`/`vds`/`vb`/`vs`) |
| `device` | Device dimensions and temperature (`w,l,nf,t`; units μm / ℃), used by the Agent to align with SUBCKT instances |

Typical structure per domain:

| Domain | group | y | x | p |
|---|---|---|---|---|
| IV output | `MOS_Id_Vds_Vgs` | `Id` | `Vds` | `Vgs(...)` |
| IV transfer | `MOS_Id_Vgs_Vds` (one Vds per group) | `Id` | `Vgs` | `NoP` |
| IG | `MOS_Igs_Vgs` | `Igs` | `Vgs` | `NoP` |
| CV | `Cds` / `Cgd` / `Cgs` | Capacitance of the same name | `Vds` | `Vgs(...)` |
| S parameters | `spar_mos_swfreq_vgs_vds` | `s11r,s11i,…,s22i` | `freq` | `NoP` |
| Pulse | `pulse_wave` | `Id,vdq,vgq` | `Time` | `NoP` |

## 2. Model Card `.lib`

HSPICE format:

```spice
.SUBCKT MYHEMT d0 g0 s0 b0 dt w = 2.0e-4 l = 2.5e-7 nf = 6
xh d0 g0 s0 b0 dt ASMHEMT_INT w=w l=l nf=nf
.model ASMHEMT_INT nmos level=81 version=101.0
+ tnom=25.0 ... (full set of ASM-HEMT parameters)
.ENDS
```

- `level=81` / `version=101.0` must match the ASM-HEMT Verilog-A version;
- The instance dimensions `w/l/nf` are overridden during simulation by the `device` field of the data (see the project documentation).

## 3. Environment Variables

See `.env.example` in the repository root:

| Variable | Description |
|---|---|
| `AGENTIC_GAN_LLM_BASE_URL` | LLM-compatible endpoint |
| `AGENTIC_GAN_LLM_API_KEY` | API key (do not commit) |
| `AGENTIC_GAN_LLM_MODEL` | Model name |
| `AGENTIC_GAN_MODEL_CARD` | Path to the initial model card |
| `AGENTIC_GAN_SOURCE` | Path to the primary data file |

## 4. Synthetic Data

If no benchmark data is available, you can construct your own following the format above (physically self-consistent Id-Vg/Id-Vd/S-parameters will suffice); the Agent's workflow does not depend on a specific device. A small synthetic example (`examples/`) will be included in the repository later.
