# modules/gan —— AgenticDevice-GaN

> English | [中文（简体）](README.md)


GaN HEMT submodule (ASM-HEMT, level=81):

- Domains: IV (id_vd / Id_Vg) · IG · CV · S-parameters (up to 20–30 GHz) · Pulse I-V
  (HSPICE backend has implemented IV / CV / S / IG; Pulse is pending)
- Knowledge base: ASM-HEMT parameter ranges/groups/coupling groups/equation summaries
- HSPICE backend implementation notes: `docs/CV-S-BACKEND.md`
- Demo data: `demo/data/` (synthetic, self-consistent)

## Files

- `agentic_gan.py`: entry point (parameter parsing, backend selection, `main()`)
- `agentic_pkg/`: graph nodes, execution core, curve/knowledge/prompt and other modules
- `backends/hspice/`: HSPICE backend (IV/CV/S/Ig)
- `config.json`: runtime thresholds (QA/search/guardrails, etc.; missing items use code defaults)
- `knowledge/`: ASM-HEMT parameter groups, equation summaries, subthreshold priors

For environment variables, see `.env.example` at the repository root; LLM configuration goes in `modules/gan/llm.env` (not committed).

## Usage

```bash
python modules/gan/agentic_gan.py --backend hspice     --model-card <card.lib> --data <data.pms>
