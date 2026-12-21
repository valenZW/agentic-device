# demo/ —— 合成数据提参演示

## 内容

```
demo/
├── data/
│   └── demo_asm_hemt_IV.pms   自洽合成，Vgs 步长 0.1 V（亚阈 6–8 点；控制台默认预填）
├── results/
│   ├── demo_output_characteristics.png   输出特性（Id–Vds，数据 vs 拟合）
│   └── demo_transfer_characteristics.png 转移特性（4 个 Vds 页，线性 + 对数）
└── gui-demo/
    ├── image.png / image2.png        中文界面截图
    └── image_en.png / image2_en.png  英文界面截图
```

## 说明

- 数据为**自洽合成**；
- 默认标准卡（原样）：纯 RMS **23.28%**（混合 28.92%）；
  一次完整运行（project `demo_fine`）后：纯 RMS **1.91%**（混合 3.70%）；
  逐页误差（混合）：id_vd 5.77%、vds=1 7.92%、vds=10 3.81%、vds=28 0.38%、vds=40 0.63%，图中同时标注。

## 复现

```bash
python modules/gan/agentic_gan.py --backend hspice \
    --model-card tools/vendor/card_asm_default.lib \
    --data demo/data/demo_asm_hemt_IV.pms
```