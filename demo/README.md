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
- 结果图为一次运行快照中数据曲线与模型曲线的对比，误差见图中标注。

## 复现

```bash
python modules/gan/agentic_gan.py --backend hspice \
    --model-card tools/vendor/card_asm_default.lib \
    --data demo/data/demo_asm_hemt_IV.pms
```