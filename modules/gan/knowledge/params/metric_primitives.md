# 曲线指标原语（对齐 SPICE `.MEASURE`）

> 目的：让 LLM 用少量原子操作组合出任意形状特征，而不是从一张固定指标表里挑。
> 语义参考 HSPICE / Spectre 的 `.MEASURE`，但我们求值的是外部数据与模型导出的曲线，不是网表。
>
> **优先使用特征模板**：常见现象（恒流阈值、亚阈摆幅、DIBL、回落比、两点比值）
> 建议直接写 `{"template":"...","params":{...}}`（实现见 `agentic_pkg/feature_templates.py`，
> 模板保证结构/符号/单位，并在展开时校验曲线与量程）；本文的 DSF 用于模板之外的形状。

⚠️ **本文所有具体指标名与曲线名/坐标都只是示例**：
- 实际曲线名必须取自数据画像（`dataset_profile` 里的可用曲线），坐标必须取自数据的真实 x 轴；
- 真正生效的特征由 agent 的 `plan` 节点对照本数据自行定义，不强制使用本文的任何一个。

## 一、原语清单（16 个）

### A. 取数（曲线 → 标量，7 个）

| 原语 | 含义 | 对应 `.MEASURE` |
|---|---|---|
| `max` / `min` | 区间内最大 / 最小值 | `MAX` / `MIN` |
| `avg` | 区间平均 | `AVG` |
| `pp` | 峰峰值 max−min | `PP` |
| `rms` | 均方根 | `RMS` |
| `integral` | 对 x 积分 | `INTEGRAL` |
| `deriv` | 一阶导数（曲线 → 曲线） | `DERIVATIVE` |

### B. 定位（2 个）

| 原语 | 含义 | 对应 |
|---|---|---|
| `find_when` | 条件满足时，取另一条曲线（或同一曲线）在该点的值 | `FIND var WHEN var=val` |
| `find_at` | 在指定 x 处取值（插值） | `FIND var AT=val` |

`when` 是 `find_when` 的退化形式：只返回事件发生的位置。

### C. 事件与区间（2 个）

| 原语 | 含义 | 对应 |
|---|---|---|
| `range` | 限定 x 区间 `[from, to]` | `FROM= / TO=` |
| `event` | 第 n 次穿越/上升/下降，或最后一次 | `RISE=n / FALL=n / CROSS=n / LAST` |

### D. 组合（1 个）

| 原语 | 含义 | 对应 |
|---|---|---|
| `param` | 嵌套表达式（算术 + 比较） | `PARAM='expr'` |

算术：`add / sub / mul / div / abs / neg / log10`
比较：`lt / le / gt / ge / eq`

### E. 优化（2 个，护栏用）

| 字段 | 含义 | 对应 |
|---|---|---|
| `goal` | 希望靠拢的目标值 | `GOAL=` |
| `weight` | 多目标冲突时的权重 | `WEIGHT=` |

## 二、原语之外的一切都用组合表达

| 特征 | 不设专用原语，用组合 |
|---|---|
| 峰值位置 | `when(max(c))` |
| 高偏压回落 | `div(sub(max(c), find_at(c, x_hi)), max(c))` |
| 膝点 | `when(deriv(c), level=0.1*max(deriv(c)))` |
| 单调递减 | `le(max(range(deriv(c), x1, x2)), tol)` |
| 跨导压缩比 | `div(find_at(deriv(c), 40), max(deriv(c)))` |
| 亚阈斜率 | `div(sub(log10(v1), log10(v2)), dx)` |
| 阈值电压 | `find_when(curve=id_vg, cond=iq=1e-3)` |
| DIBL | `sub(vth@low_vds, vth@high_vds)` |

## 三、曲线引用

```
{"curve": {"group": "id_vd", "at": {"vgs": 0}}}
```

或简写字符串：`"id_vd@vgs=0"`。

`group` 取值来自数据画像（`dataset_profile.pages[].kind`），`at` 是固定条件。

## 四、示例

### 峰值位置 + 峰值

```json
{"op": "when", "cond": {"op": "max", "curve": "id_vd@vgs=0"}}
```

### 高偏压回落（峰值之后到曲线末端的相对跌幅）

```json
{"op": "div",
 "a": {"op": "sub",
       "a": {"op": "max", "curve": C},
       "b": {"op": "find_at", "curve": C, "x": X_hi}},
 "b": {"op": "max", "curve": C}}
```

### 单调递减（带容差）

```json
{"op": "le",
 "a": {"op": "max",
       "curve": {"op": "deriv", "curve": "id_vd@vgs=0"},
       "range": [20, 40]},
 "b": 0.02}
```

## 五、护栏

```json
{"name": "高场回落深度",
 "expr": { ...该特征的表达式... },
 "rule": {"type": "max_drift", "tol": 0.15},
 "severity": "hard",
 "weight": 1.0}
```

`baseline` 由代码在数据侧求值得到，LLM 不填。
