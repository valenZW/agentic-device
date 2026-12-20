# HSPICE Backend: CV / S-Parameter Implementation Notes

> English | [中文（简体）](CV-S-BACKEND.md)


This document describes the implementation methods for the CV (capacitance) and S-parameter channels in `modules/gan/backends/hspice/`.
All conclusions come from point-by-point alignment verification against the reference data (`.pms`).

## 1. AC Analysis Basics

HSPICE's `.print ac im(X) ip(X)` outputs "magnitude + phase (degrees)"; capacitance extraction:

```
C = Im(I) / ω = |I|·sin(φ) / ω,   ω = 2πf
```

Measured frequency independence: results at 1 kHz and 1 MHz are bit-for-bit identical (taking the flat region of the capacitance, the implementation fixes the frequency at 1 MHz).

## 2. CV: Terminal Current Method

Port 1=d, 2=g, s/b grounded. Two AC excitations yield the two-port Y matrix:

| Excitation | Extraction |
|---|---|
| VD ac=1, VG ac=0 | Y11 = −i(VD), Y21 = −i(VG) |
| VG ac=1, VD ac=0 | Y12 = −i(VD), Y22 = −i(VG) |

```
Cgg = Im(Y22)/ω       （= Cgs + Cgd）
Cgd = -Im(Y21)/ω      （Y21 = -jωCgd）
Cdd = Im(Y11)/ω       （= Cds + Cgd）
→ Cgs = Cgg - Cgd；Cds = Cdd - Cgd
```

**Definition verification**: The terminal current method results match the reference data definition (the ASM-HEMT access region is purely resistive, junction capacitance defaults to 0). Point-by-point comparison of the fitted card against the reference CV data gives residuals of about 2% for Cgs and about 8% for Cgd (the residuals come from card parameters, not method error).

## 3. S-Parameters: AC Sweep + Y→S

Port direction: port1 = gate (input), port2 = drain (output); data components s11/s22
are the gate/drain reflections and s21 is the forward gain. Reference impedance Z0=50Ω:

```
S = (I - Z0·Y)(I + Z0·Y)^-1
```

In S-parameter simulation the thermal node is grounded (the MeQLab S view treats it as
isothermal); IV simulation still uses `rdt dt 0 1e9` (adiabatic, with self-heating).
Each convention is aligned with its corresponding view's data.

The frequency grid is taken from the data x-axis (0.1–20 GHz, linear or logarithmic both work).
**Error definition**: The reference data's S view is organized as "one page = one bias, within a page 8 real/imaginary component curves (s11r…s22i) merged to compute (RMS+MAX)/2", and both `load_curves` and the model side output 8 components.

## 4. Batch Bias Instance Method (Performance-Critical)

HSPICE's `.ac` accepts only one DC operating point, so point-by-point simulation = 10 s × N points, which is unacceptable.
**Place N device copies in one netlist** (each copy has its own set of bias sources, sharing the same `.model`), and solve the entire grid in a single AC analysis:

```
X0  d0 g0 0 0 dt0 MYHEMT w=... nf=1
VD0 d0 0 <vds0> ac 1
VG0 g0 0 <vgs0> ac 0
rdt0 dt0 0 1e9
...（×N）
.ac lin <npt> <f0> <f1>
```

Measured: CV with 101 bias points = 2 AC analyses in about 40 s; S-parameters with 5 biases × 200 frequency points = 2 AC analyses in about 40 s.

## 5. Ig (Gate Current)

Adding one more line `.print dc i(VG)` to the same DC sweep yields the Ig curve, `Ig = −i(VG)`;
no new analysis type is needed.

## 6. Known Pitfalls

- HSPICE cannot open paths containing non-ASCII characters → put cards and netlists in an ASCII working directory;
- A netlist can contain only **one** `.dc` / `.ac` (with multiple, only the last one produces a table);
- Thermal-node termination depends on the domain: IV uses approximately floating `rdt dt 0 1e9` (with self-heating, aligned with MeQLab IV data), while S-parameters ground it, `rdt dt 0 0` (isothermal, aligned with the MeQLab S view). Using the wrong one makes on-state S21 off by about 20%, or makes high-Vds IV current several times too large (ASM-HEMT `shmod=1`);
- The DC operating point of an AC analysis is determined by each source's DC value; the AC magnitude is specified separately with `ac 1`.

## 7. Current Limitations

- The S-parameter error convention has been aligned point-by-point on the T1/S2/S3 truth cards (four components, 0.1–30 GHz, RMS 1e-6~1e-5);
- The CV and S channels have been verified for generation and error calculation, but have not yet been used as search targets in a full agent run.
