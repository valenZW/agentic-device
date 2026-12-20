# tools/

> English | [中文（简体）](README.md)


The open-source version is positioned as a **HSPICE backend**, and the toolchain does not depend on MeQLab (as of 2026-12-18, MeQLab-specific scripts `instance_guard.py` / `vm_shape.py` / `vm_vec.py` were removed).

## General Operations

| File | Purpose |
|---|---|
| `check_card_ranges.py` | Validate model cards against the ASM-HEMT parameter definition domain (HSPICE will directly FATAL on out-of-range values; recommended to run beforehand) |
| `make_resume.py` | Generate `AGENTIC_GAN_INIT_PARAMS` (with device fingerprint) from a run checkpoint |
| `watchdog.py` | Long-task watchdog: automatically restart on abnormal exit, resume from checkpoint (fixed HSPICE backend, `--model-card` required) |
| `health_check.py` | Environment self-check: agent process / log stagnation / HSPICE toolchain readiness |

## HSPICE-Specific

| File | Purpose |
|---|---|
| `hspice_smoke.py` | HSPICE smoke test: license, VA compilation, DC sweep |
| `make_default_card.py` | Generate a baseline card from `asmhemt.va` MPR macro default values (for parameter extraction testing) |
| `exp_cv_hspice.py` | CV methodology experiment: batch bias instance method vs. reference data |
| `exp_sparams_hspice.py` | S-parameter methodology experiment: AC sweep + Y→S vs. reference data |

## Bilingual Build (i18n)

| File | Purpose |
|---|---|
| `i18n_build_en.py` | Chinese prompts → English (generates `agentic_pkg/prompts_en.py`) |
| `i18n_build_knowledge.py` | Parameter English desc → Chinese `desc_zh` (written back to `all.json`) |
| `i18n_build_docs.py` | Chinese docs → `*.en.md`; README English main entry + `README.zh-CN.md` |

Language selection: `AGENTIC_GAN_PROMPT_LANG=zh` (default) or `en`.
Please review the generated results manually before releasing them with the package.

## vendor/

| File | Description |
|---|---|
| `vendor/asmhemt.va` | ASM-HEMT source code (ECL-2.0, retain original copyright header) |
| `vendor/card_asm_default.lib` | Baseline card generated from VA default values |
| `LICENSES/ASM-HEMT-LICENSE.txt` | Copy of the ECL-2.0 license |

## Sanitization Checklist Before Inclusion

- Change all host addresses and SSH private key paths to configuration;
- Remove local absolute paths (override the HSPICE installation directory with `AGENTIC_GAN_HSPICE_HOME`);
- `vendor/asmhemt.va` must retain the original copyright header and ECL-2.0 declaration.
