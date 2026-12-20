# HSPICE 后端：CV / S 参数实现说明

> [English](CV-S-BACKEND.en.md) | 中文（简体）


本文说明 `modules/gan/backends/hspice/` 中 CV（电容）与 S 参数通道的实现方法。
所有结论来自与基准数据（`.pms`）的逐点对齐验证。

## 1. AC 分析基础

HSPICE 的 `.print ac im(X) ip(X)` 输出「幅值 + 相位（度）」；电容提取：

```
C = Im(I) / ω = |I|·sin(φ) / ω,   ω = 2πf
```

实测频率无关性：1 kHz 与 1 MHz 结果逐位一致（取电容平坦段，实现固定用 1 MHz）。

## 2. CV：端电流法

端口 1=d、2=g，s/b 接地。两次 AC 激励得到两端口 Y 矩阵：

| 激励 | 提取 |
|---|---|
| VD ac=1, VG ac=0 | Y11 = −i(VD)，Y21 = −i(VG) |
| VG ac=1, VD ac=0 | Y12 = −i(VD)，Y22 = −i(VG) |

```
Cgg = Im(Y22)/ω       （= Cgs + Cgd）
Cgd = -Im(Y21)/ω      （Y21 = -jωCgd）
Cdd = Im(Y11)/ω       （= Cds + Cgd）
→ Cgs = Cgg - Cgd；Cds = Cdd - Cgd
```

**口径验证**：端电流法结果即基准数据口径（ASM-HEMT access 区为纯电阻、
结电容默认 0）。已用拟合卡与基准 CV 数据逐点比对，Cgs 残差约 2%、Cgd 约 8%
（残差来自卡参数，非方法误差）。

## 3. S 参数：AC 扫描 + Y→S

端口方向：port1=gate（栅，输入）、port2=drain（漏，输出）；数据分量 s11/s22
分别对应栅/漏反射，s21 为正向增益。参考阻抗 Z0=50Ω：

```
S = (I - Z0·Y)(I + Z0·Y)^-1
```

S 仿真中热节点接地（MeQLab 的 S 视图按等温处理）；IV 仿真仍用
`rdt dt 0 1e9`（绝热、含自热），两者各自与对应视图的数据对齐。

频率网格取数据 x 轴（0.1–20 GHz 线性/对数均可）。
**误差口径**：基准数据的 S 视图按「一页 = 一个偏置，页内 8 条实/虚分量曲线
（s11r…s22i）合并算 (RMS+MAX)/2」组织，`load_curves` 与模型侧均按 8 条分量输出。

## 4. 批量偏置实例法（性能关键）

HSPICE 的 `.ac` 只接受一个 DC 工作点，逐点仿真 = 10 s × N 点，不可接受。
**在一个网表里放 N 个器件副本**（每个副本一组独立偏置源、同一 `.model`），
一次 AC 求解整条网格：

```
X0  d0 g0 0 0 dt0 MYHEMT w=... nf=1
VD0 d0 0 <vds0> ac 1
VG0 g0 0 <vgs0> ac 0
rdt0 dt0 0 1e9
...（×N）
.ac lin <npt> <f0> <f1>
```

实测：CV 101 个偏置点 = 2 次 AC 约 40 s；S 参数 5 偏置 × 200 频点 = 2 次 AC 约 40 s。

## 5. Ig（栅电流）

同一次 DC 扫描多打一行 `.print dc i(VG)` 即得 Ig 曲线，`Ig = −i(VG)`；
不需要新的分析类型。

## 6. 已知坑

- HSPICE 打不开含非 ASCII 字符的路径 → 卡与网表放 ASCII 工作目录；
- 一个网表只能放**一条** `.dc` / `.ac`（多条时只有最后一条出表）；
- 热节点接法按域区分：IV 用近似浮空 `rdt dt 0 1e9`（含自热，与 MeQLab IV 数据
  对齐）；S 参数用接地 `rdt dt 0 0`（等温，与 MeQLab S 视图数据对齐）。接反会让
  导通态 S21 偏差约 20%，或高压 IV 电流偏大数倍（ASM-HEMT `shmod=1`）；
- AC 分析的 DC 工作点由各源 DC 值决定，AC 幅度单独用 `ac 1` 指定。

## 7. 当前限制

- S 参数误差口径已在 T1/S2/S3 真值卡上逐点对齐（四分量、0.1–30 GHz，RMS 1e-6~1e-5）；
- CV、S 通道已验证生成与误差计算，尚未在完整 agent 运行中作为搜索目标使用。