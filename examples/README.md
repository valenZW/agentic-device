# examples/

## data/

示例数据位于 `demo/data/demo_asm_hemt_IV.pms` —— **自洽合成**（Vgs 步长 0.1 V，亚阈 6–8 点；控制台默认预填）。

生成方式（需要一张模型卡）：

```bash
python tools/make_demo_data.py --card <card.lib> \
    --out demo/data/demo_asm_hemt_IV.pms \
    --vgs=-3:0:0.1 --vds=0:40:1 --vds-pages 1,10,28,40 \
    --w-um 1200 --l-um 0.25
```

- 数据格式见 `docs/DATA-FORMAT.md`；
- 基线模型卡可用 `tools/vendor/card_asm_default.lib`；
- LLM 配置模板见根目录 `.env.example`（复制为 `modules/gan/llm.env`）；
- 提参结果图见 `demo/results/`。
