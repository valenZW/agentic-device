# demo/ — Synthetic-Data Parameter Extraction Demo

## Contents

```
demo/
├── data/
│   └── demo_asm_hemt_IV.pms   self-consistent synthetic, Vgs step 0.1 V (6–8 subthreshold points; console default)
├── results/
│   ├── demo_output_characteristics.png   output characteristics (Id–Vds, data vs fit)
│   └── demo_transfer_characteristics.png transfer characteristics (4 Vds pages, linear + log)
└── gui-demo/
    ├── image.png / image2.png        Chinese UI screenshots
    └── image_en.png / image2_en.png  English UI screenshots
```

## Notes

- The data are **self-consistent synthetic**;
- The results come from one full run (project `demo_fine`): aggregate mixed error
  **0.0370**; per-page errors: id_vd 5.77%, vds=1 7.92%, vds=10 3.81%,
  vds=28 0.38%, vds=40 0.63%, also annotated in the figures.

## Reproduce

```bash
python modules/gan/agentic_gan.py --backend hspice \
    --model-card tools/vendor/card_asm_default.lib \
    --data demo/data/demo_asm_hemt_IV.pms
```