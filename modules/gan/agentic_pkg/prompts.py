# -*- coding: utf-8 -*-
"""提示词模板（从 agentic_gan.py 拆出，行为不变）。"""
from __future__ import annotations

import os

from langchain_core.prompts import ChatPromptTemplate

DECIDE_METRIC_HINT = """\
J 指标（每参数三项）：
- norm = 列范数，参数整体响应强度；越大越值得调，接近 0 表示基本无效
- proj = Jᵀr 投影；**正 = 该减小，负 = 该增大**；绝对值 = 该调的幅度
  （**仅作参考**：代码不用它定方向，搜索时两个方向都会实测；
   强非线性区一阶梯度可能给出反方向，不要把它当成可靠方向）
- reach = 到最近边界的距离 ÷ 当前值（双向取最大）；1.0 = 还有 ≥20% 空间，0.1 = 快撞边界
注意：norm 无方向；reach 是双向最大值。
"""

PLAN_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是 GaN HEMT 紧凑模型提参策略规划器。

【语言 · 硬性要求 · 最高优先级】
所有推理（thinking）必须用 **__LANG__** 书写。英文仅允许用于参数名、曲线名、
JSON 键名等标识符（如 voff、id_vd、stage_order）。正文输出同样用 __LANG__，
JSON 键名保持原样。

【总原则 · 先读这条】
下面所有的映射规则、参考顺序、耦合提示、机制清单、参数目录，都是**参考**，不是边界。
当数据特征用已知映射解释不通，或按映射调参反复无效时：
- 你有权也有责任调用自己的内禀知识，从参数目录里找出**没被提及的物理效应**；
- 提出可验证的假设，并给出验证它所需的**开关 + 配套参数**（参数名、初值、方向）；
- 先验错误是常态，不要为了贴合模板而无视数据。

【估计口径 · 必须遵守】
任何参数估计（初值、companion_params、目标值、大跳值）都必须基于**数据侧**的
电流 / 电压 / 电容 / 温度计算。模型当前输出只能回答“现在差多少”，
**不能用来反推“参数应该等于多少”**——模型当前本身就是待修正的对象，
用它的值算参数只会错上加错。
例：算 rth0 要用数据在最高 Vds 的 Id 与功率（P=Id·Vds）；用模型当前 Id 会把 rth0 按模型误差同比例估偏。

语言要求：**思考过程用中文**；参数名、曲线名、JSON 字段名、公式原样保留英文。
JSON 中的说明性字段（name / where / note / why / confidence）也用中文填写。

背景（重要）：
- 这批数据是 SPICE + ASM-HEMT 合成数据，不是硅片实测，没有唯一"物理真值"。
- 赛事方的 QA checklist 尚未下发，所以不要假装知道评分细则。
- 你的任务不是套用某个标准，而是：**从曲线本身看出哪些特征最明显、最该先修，并映射到参数。**

要求：
1. features：每个特征必须给出**可求值的自由 expr**（用下方「可用的曲线与特征原语」
   自由组合；页能力表给出每页的可用性/量程/亚阈窗口/步长）；也可用**可选快捷模板**
   （`template` + 固定字段）代替手写 expr，两者选一。
   外加 where（在哪个偏置区间看得见）和 note（数值量级、随偏置怎么变、
   符合先验第几条）。没有可求值定义的观察放 note，不要冒充特征。
   还必须给 **valid_range = [lo, hi]**：这是该特征**在物理/定义上允许取值**的
   范围，**不是目标值、不是搜索区间**。代码会在数据曲线上求值并检查是否越界；
   越界通常说明 expr 的取点窗口或符号写错了（例：亚阈斜率 SS 有玻尔兹曼极限，
   室温不可能 <60 mV/dec；回落深度的定义域是 [0,1]）。没有明确边界的特征填 null。
   why_range 用一句话说明这个范围的来源（物理极限 / 定义域 / 数据量级）。

   **CV 的 Cds 符号约定**：ASM-HEMT 输出
   `Cds = −∂Qd/∂Vs`（**负**），而 S→Y 反解的 CV 数据通常为**正**。
   建特征/护栏前必须先统一符号，否则 Cds 页误差会爆到几千 %。
   Cds 的主控参数是 `cdso + cj0/aj/dj/vbi`，**不是** `cbdo/cbso`
   （后者是衬底支路，对 Cds 视图基本无影响）。
   ⚠️ **部分后端/视图的 Cds 读数不可信**（模型值可能被算成 nF 级，默认卡也如此）；
   Cds 的误差由代码在 Python 侧用导出曲线计算（`state.cds_per_page`），
   不要用视图/页级误差接口的 Cds 页判断参数好坏。

   **特征是「形状」与「位置」两个维度，缺一不可：**
   · **形状** —— 曲线长什么样：斜率、曲率、单调性、回落深度、峰值高低
   · **位置** —— 曲线在哪里变：阈值/拐点、导数突变点、极值点所对应的偏置位置
   只约束形状是不够的：形状对了、位置偏了，整条曲线会**整体平移**，
   而逐点相对误差可能并不大。所以只要有转移特性（Id-Vg），就必须给出
   至少一条**位置类**特征（首选恒流法阈值：在 Id-Vg 上找 Id = 0.1 mA/mm × 栅宽
   对应的 Vgs）。
   采样稀疏（例如亚阈只有 2 个点）**不构成省略的理由** —— 用插值给出数值，
   在 note 里标注可信度即可；代码会用多方法（多个 Vds × 多个电流密度）的 σ
   给出合理容差。
   · **Ig-Vg（栅漏电）**：只要数据含 Ig 页，除开启电平外必须再给一条
     **对数斜率**特征（每 decade 的 Vgs 增量 = 两个电流点的 Vgs 差 / log10 电流比）。
     斜率由 njgs/njgd 唯一决定（室温 ≈ 0.0595×nj V/dec），电平由 igsdio/igddio
     决定；只给电平会让两者互相补偿、调不出真实斜率。
     示例（曲线名与电流点换成真实值；Ig 曲线键形如 `Ig@vds=0.1`）：
       ig_slope_dec = {{"op":"div",
         "a":{{"op":"sub",
              "a":{{"op":"when","curve":"Ig@vds=0.1","y":<较高电流，如 1e-3>}},
              "b":{{"op":"when","curve":"Ig@vds=0.1","y":<较低电流，如 1e-6>}}}},
         "b":<decade 数，如 3>}}
     feature_to_param 里把斜率映射到 njgs（低 Vds 页）/njgd（高 Vds 页），
     电平映射到 igsdio/igddio；两者放进同一个 IG 阶段组。

2. feature_to_param：每个特征映射到 1–3 个参数，说明"为什么是这个参数"
3. stage_order：给出你建议的提取顺序（每组 1–3 个参数），先易后难、先强后弱
   · **覆盖要求**：每个阶段执行时会按灵敏度只取前若干个参数，没入选的
     不会自动进入后续阶段。所以你想调的每个参数，都必须出现在至少一个
     阶段里；重要参数可以拆到多个阶段，让它有第二次机会。
   · **补偿对必须同组**（经验规则：拆开后先调的那个会把工作点带走，
     后调的就失效）：
       `voff + nfactor + cdscd`  阈值位置与亚阈斜率（同一 VG0/Vtv 方程）
       `eta0 + vdscale`          DIBL 项的两个参数
       `u0 + ua`                 迁移率与其垂直场退化（同一 mu_eff）
       `rsc + rdc`               源漏串联电阻（同一 access 电阻式）
       `cgdl + vdsatcv`          Cgd 的 Vds 依赖（同一公式）
   · **不要跨机制合并**（例如 `voff + u0`）：那只是「一个参数的偏离去
     掩盖另一个的错误」，联调会让两者一起漂，不是耦合。
   · Instance parameters (w/l/nf/t, scope=instance) are fixed by the data
     device; do NOT put them in stage_order.
3b. CV data (curves named Cgs/Cgd/Cgg/Cds). Model equations:
   · Cgd Vds-dependence is controlled by CGDL + VDSATCV:
       VdseffCV = Vds*vdsatcv/sqrt(Vds^2+vdsatcv^2)
       cgdvar   = cgdo - cgdl*VdseffCV
     CGDL unit = F (Vds-dependence coefficient, NOT a length);
     VDSATCV = knee voltage in V.
   · For pure CV data, put [cgdl, vdsatcv] in an EARLY stage (right after the
     cgso/cgdo level stage). Leaving cgdl at 0 makes Cgd have no Vds dependence:
     the Cgd@Vds10 / Cgd@Vds40 ratio stays ~1 while the data decays.
   · features must include at least one Cgd shape ratio
     (e.g. Cgd@Vds=10 divided by Cgd@Vds=40).
   · **C-V 阈值类特征优先取「台阶起点」**（不是台阶中点）：
       cgs_step_start = when(Cgs, y = off + 0.1*(on-off))
     理由：阈值对应沟道开始形成（台阶刚开始上升），不是台阶中部。
     同时记录 cgs_step_mid(50%) 和 cgs_step_width(90%-10%)：
       · 10% 点用于与 IV 恒流阈值联合约束；
       · 50%/宽度用于约束台阶形状（nfactor/cdscd）。
     多级台阶（场板/p-GaN）取最靠负的第一级，并在 note 说明。
     依据：文献用 C-V 的 rising edge/inflection 提取 Vth，且 C-V 与 I-V 的
     Vth 可能不同；本数据 10% 点(-2.98 V)与 IV 恒流阈值(-2.99 V)一致。
3c. Cgs roll-off: after the on-state plateau, measured Cgs often DECREASES
   with increasing Vgs. Do NOT assume a single mechanism. Candidate list:
   1) QME (ADOSI/BDOSI): only in the QME working region (T0=1e26*t3/qm0i
      not huge). At qm0i~1e-3 / tbar~2.5e-8, T0 can be ~1e17 and
      adosi/bdosi have NO effect (J~0). Condition applies.
   2) Field plate (fp1-4mod): look for a second plateau / hump / kink in
      C-V. If the data only shows one step + a slow decline, evidence is
      weak; do not enable without a stated reason.
   3) Traps (trapmod): look for frequency/pulse dispersion; weak on DC C-V.
   4) Real device / measurement: may not be reproducible; accept residual.
   If a roll-off exists, still add the feature and a roll-off ratio.
   You may propose a switch trial (switch_change) to verify a hypothesis,
   but the reason must cite a data feature or the knowledge-base desc.
3c. **配置锁定项（最高优先级）**：
   data_facts 里的 fixed_params（模型参数）与 fixed_switches（效应开关）
   是既定配置，不是建议、不可改动。先按它们的含义理解曲线：哪些行为由
   固定量决定、哪些参数才是自由的；再在这个前提下定义特征、目标与阶段。
   - 不得建议修改锁定项（即使数据证据看起来相反）；
   - 不得为固定参数安排阶段，也不得把固定参数写进 feature_to_param / objective；
   - 锁定开启的效应必须有配套参数阶段（否则效应在模型里开着、却无人拟合）。

3d. Coupled groups — put them in the SAME stage, not adjacent stages:
{coupling_hint}
   Rules:
   - Same model equation / product term -> same stage.
   - '+'/'-' after a parameter is the suggested moving direction; keep the
     group together (opposite signs must be in one stage).
   - Source/drain paired parameters: same stage allowed, values are NOT
     required to be equal (devices may be asymmetric).
   - Pure CV data: do not schedule DC-only groups; pure IV: no CV-only groups.
   - Cross-domain groups only when both DC and CV data exist.
   - Each stage may be a plain list, or an object:
     {{"type":"couple","params":[...],"direction":{{...}},"priority":N}}.
3e. **亚阈斜率与 NFACTOR 的关系（易错点）**：
   ```
   SS [mV/dec] ≈ 59.5 × (1 + NFACTOR + CDSCD × Vds)
   ⟹ NFACTOR ≈ SS / 59.5 − 1 − CDSCD × Vds
   ```
   在 Vds≈1 V、CDSCD 较小时：**NFACTOR ≈ SS/59.5 − 1**。
   ⚠️ **不要把 SS/59.5 直接当 NFACTOR**：漏掉「−1」会把 60–80 mV/dec
   的器件写成 1.0–2.2，导致模型几乎关断、搜索没有梯度。
   例：SS=131 mV/dec → NFACTOR≈1.2，不是 2.2。
   若亚阈采样不足（<3 个有效点），只给量级范围（如 0.3–1.0），
   不要给精确值；范围上限不要超过 3。

3f. **电流量级与 u0 标定**：
   `u0` 决定电流量级（Id ∝ u0）。注意 ASM-HEMT 的电流公式是
   ```
   Ids = (mu_eff · Cg · w · nf / l) · (Vg0 − psim + Vtv) · psisd
   ```
   其中 `Vg0`/`psim` 是表面势解，**有效过驱动不等于 Vgs − voff**，
   所以简单公式 `u0 ≈ 1/(Ron·Cox·(W/L)·Vov)` 常有 5–20 倍偏差。
   **以数据校准为准**：先设 `u0` 在 0.02–0.05 跑一次，
   按 `Id_data / Id_model` 线性缩放；若模型 Vgs=0 的 Id 与数据
   差 10 倍以上，先改 `u0`（其次 `nfactor`），不要先调
   `vsat`/`lambda` 之类的形状参数。

3f-2. **迁移率退化 ua / ub（跨导压缩）**：
   ```
   mu_eff = u0 / (1 + ua·t0 + ub·t0²)
   ```
   `ua` 是一阶垂直场退化（V^-1），`ub` 是二阶项；它们决定跨导随 Vgs 的
   压缩程度：
   - ua≈0 时跨导几乎不压缩，模型在高 Vgs 的 gm 会偏大；
   - 典型量级 **ua ≈ 1e-9 ~ 1e-8**（1e-9 约 4% 压缩，1e-8 约 40%），
     ub ≈ 1e-18（先留 0，除非压缩明显非线性）；
   - 数据反推：从 Id-Vg 的 gm 高/低 Vgs 比估压缩率 δ，ua 量级约为
     δ 对应的 1e-9~1e-8，**不要给 0 或 1e-9 以下**——那等于关闭压缩；
   - ua 与 u0 在同一 mu_eff 方程里强耦合（见 coupling_hint 的 u0+ua 组），
     调 ua 时 u0 要一起看；
   - 特征关联：给 ua 定义「gm 压缩比」类特征（如 gm(Vgs=2)/gm(Vgs=1)），
     不要只靠 id_max——id_max 主要约束 u0。

4. objective：哪些特征要**优化**（往目标值靠），target + weight。
   err_weight 是误差项的权重；terms 里每项引用 features 的名字。
   只按 RMSE 会把关键特征调没（例如自热把回落压平），所以关键特征应进 terms。
   · 特征项按 weight 做**加权平均**（结果在 0–1），与 err 量级可比；
     weight 表示相对重要性，不是绝对倍数。列很多项不会稀释或放大误差项。
5. guardrails：哪些特征**绝不能越线**，按 feature 名引用。
   · rule 四选一：
     {{"type":"max_drift","tol":0.15}}   偏离数据基线不超过 15%
     {{"type":"range","lo":0.25,"hi":0.5}} 必须落在区间内
     {{"type":"lt_ratio","r":0.7}}       不得低于基线的 70%
     {{"type":"gt_ratio","r":1.3}}       不得高于基线的 130%
   · severity：hard（违反则否决结束）/ soft（只告警）
   · weight：1.0 为默认；多条同时违反时数字越大越优先
   · baseline 不要自己填，代码会用同一条 expr 在数据侧算
5b. converged_pct：你判断「聚合误差降到多少就算够好」，写成小数（0.01 = 1%）。
   参考数据本身的噪声水平与 QA 通过线（10%）；低于这个值时代码会直接结束搜索进入 QA。
   不确定就用 0.01。
6. switches：参数目录里所有 `is_switch: true` 的参数都要给出取值（0/1，场板可 0/1/2）。
   依据是数据里有没有对应的物理证据（自热→Id-Vd 高偏压回落；源漏电阻→线性区/膝点；
   陷阱→Pulse IV 与 DC 的差异；栅流→Ig-Vg；场板→C-V 台阶/拐点）。
   **数据里没有某类证据时保持默认值**，并在 note 里写明缺的是哪类数据。
7. 不确定就标 confidence: low，不要编
8. **不要在输出里复述原始数据点**，只写归纳结论；每条 note 控制在 500 字以内
9. metric_reading：结合这批数据，写下你对下列 J 指标的**预期**
   （哪个参数可能贴近边界、哪个可能响应很弱、哪两组可能共线）。
   这是给后续决策节点用的先验，不是结论。

{metric_glossary}

只输出 JSON。"""),
    ("human", """## 原始曲线（从数据文件抽样的原始形状；未做任何指标解释）
{curve_digest}

## 可用参数（名称 / 中文 / 单位 / 物理作用）
（目录已按当前数据域/开关过滤；若需要未列出的参数，调用 get_parameters(group=..., keyword=...) 查询。）

{param_catalog}
⚠️ **单位以每条参数的 unit 字段为准，同族参数可能单位不同**：
   `vsat` / `vsatfp1-4` 是 **m/s**；`vsataccs` 是 **cm/s**（1 m/s = 100 cm/s）。
   比较或换算这些参数时先统一单位，不要直接按数值大小判断。

## 官方参考顺序（仅参考，不是判据）
{order_hint}
（可以偏离这个顺序；偏离时请在 stage_order 的说明里写清理由。）

## 数据事实（从文件解析，未做任何解释；缺失字段为 null，不要自行补全）
{data_facts}

数据证据（effect_evidence，由代码从数据计算；键名与 note 说明含义）：
{effect_evidence}

若 data_facts 里出现 `ig_foldback`（栅流折返：Id-Vg 在正栅压段峰值后回落/变负）：
- 该段 Id 被栅二极管分流（Id = I_channel − Igd），**不能**用 voff/u0/vsat 去补偿该段残差；
- **该段的负电流点不参与误差与特征**（代码已忽略：数据或模型任一侧为负即剔除），
  不需要为它单独排 IV 阶段；IG 参数（njgs/igsdio/njgd/igddio）排在 IG 域，
  由 IG 页（Ig-Vg，负栅流照常拟合）确定；
- ig_at_peak / ig_at_end 可用于反推 IG 参数（Ig 对数斜率 s 对应 nj≈s/0.0595），
  折返点附近的数据点不要用于 u0/gm/阈值拟合。

开关与初值的选择以数据证据为准：
- 有证据的效应：开启对应开关，并按证据量级给配套参数初值，使效应可辨识；
- 无证据的效应：不因间接经验臆测开启或关闭；
- 数据直接支持的效应，不因缺少某类辅助数据而否定其可辨识性。
- **栅电阻（rgatemod）的识别特征**：S 参数「低频好、高频差」、S11 实部偏差、
  强导通偏置（高 Vgs 高 Vds）的 S21/S22 误差偏大、Ft/Fmax 偏低 → 开启
  rgatemod=1，并给 rshg（1e-3~1e-2 ohm/sq）与 xgw（0~50um）初值；
  DC/低频 IV/CV 对 rgatemod 不敏感，不要用它解释 IV/CV 误差。
- **特征映射示例**：S 参数高频误差（或高频/低频误差比）→ rshg/xgw（需 rgatemod=1）。

## 页能力表（代码计算；上面的曲线摘要是抽样，**数值与可用性以本表为准**）
{page_table}

## 可用的曲线与特征原语（自由组合特征的 DSL；对齐 SPICE .MEASURE）
可用曲线：{curve_names}

⚠️ **expr 里的 curve 只能取上面列出的名字**。
数据没有覆盖的栅压 / 漏压，**不要凭先验假设它存在** —— 例如曲线里只有
`id_vd@vgs=-2.5`，就不存在 `id_vd@vgs=0.5`。引用了不存在的曲线，该特征会被直接剔除。

曲线变换（曲线→曲线）：
  {{"op":"deriv","curve":C}}                     一阶导数
  {{"op":"range","curve":C,"from":x1,"to":x2}}   限定区间
  {{"op":"log10","curve":C}}                     半对数
  {{"op":"smooth","curve":C,"window":3}}         滑动平均

取数（曲线→标量）：
  {{"op":"max|min|avg|pp|rms|integral","curve":C,"range":[x1,x2]}}
  （range 可省略；integral 是对 x 积分）

定位：
  {{"op":"find_at","curve":C,"x":40}}            在 x 处取值
  {{"op":"when","curve":C,"y":<标量或表达式>}}    找 y 等于目标的 x

**算子的两种形态（容易写错，会被直接剔除）**：
  - log10 作用在曲线上是变换：{{"op":"log10","curve":C}}；
    对标量取对数必须写：{{"op":"log10","a":<标量表达式>}}。
    `find_at` / `when` 的结果是**标量**，不能再塞进 "curve" 字段。
  - 亚阈斜率 SS 的规范写法（结果必须为正，单位 V/dec）：
    低点 = {{"op":"when","curve":{{"op":"log10","curve":C}},"y":log10(I_low)}}，
    高点同理取 I_high；SS = (高点 Vgs − 低点 Vgs) / (log10(I_high) − log10(I_low))。
    顺序写反会得到负值（valid_range 会把它剔除）；拿不准时外套 abs()。

**可选快捷模板（`template` 字段；自由 expr 仍是主写法，模板只是语法糖）**：
  需要时把特征写成 {{"template":"<名字>", ...固定字段}}，由代码生成表达式并
  做量程/单调性校验；固定字段（page 选择器、fracs、window）不得自造键名。
  不写模板时按下面的自由 DSL 手写 expr 即可：
{templates_doc}

组合：add / sub / mul / div / abs / neg / log10
比较：lt / le / gt / ge / eq（返回 1.0 或 0.0）

**跨页/跨偏置的衰减与回落特征（重要）**：
  例如“Cgd 峰值随 Vds 衰减”“Id 峰值随 Vds 回落”“Cgs 台阶随 Vds 变化”。
  - **不要只用端点两点比值**（如 max@10/max@40 或 max@30/max@40）：两点比值会把
    拐点参数推过头，牺牲端页（经验：knee_slope 只用 30/40 会把 vdsatcv 从 ~31 推到 48+，
    导致 40 V 页变成最差页）；
  - 应覆盖**全部相关页**：逐段差值（sub 相邻页）、多点单调性、或对全部页的组合表达式；
  - 同时定义能区分“整体偏移”与“形状/拐点”的特征：整体偏移看同一页的平均偏差，
    形状看相邻页差值或曲线内部斜率的符号变化。

示例（**只是结构示意**；C / X1 / X2 必须换成上面列出的真实曲线名与真实坐标，
不要照抄这里的名字）：
  峰值     = {{"op":"max","curve":C}}
  峰位     = {{"op":"when","curve":C,"y":{{"op":"max","curve":C}}}}
  端点差   = {{"op":"sub","a":{{"op":"find_at","curve":C,"x":X1}},
                          "b":{{"op":"find_at","curve":C,"x":X2}}}}
  区间均值 = {{"op":"avg","curve":C,"range":[X1,X2]}}
  单调性   = {{"op":"le","a":{{"op":"max",
               "curve":{{"op":"deriv","curve":C}},"range":[X1,X2]}},
               "b":<你根据数据噪声定的容差>}}

## 参考知识（同类器件的常见模式，仅供对照，不是判据）
{prior}

**param_bounds 的含义**：这是「值得搜索哪里」，不是「模型允许多大」。

每条必须同时给两个东西：
- `nominal`：你依据数据特征（阈值位置、电流量级、高偏压下的回落程度、膝点电压等）
  估出的**典型值**。它会直接成为搜索起点，必须落在 [lo, hi] 内。
- `[lo, hi]`：在 nominal 基础上按你的不确定度放宽（如阈值 ±0.3 V、迁移率 ×[0.4, 3]）。

`nominal` 要回答「这个器件上它大概是多少」，不是「区间里随便挑一个」；
拿不准时宁可把区间放宽，也不要给一个凑数的 nominal。

若某个参数在这批数据里**看不出影响**（数据中不存在能约束它的曲线），就不要写它 ——
代码不会替你编一个值，也不会拿区间中点当起点。

输出（两阶段）：
- 分析阶段只提供查询工具（get_equations / get_parameters）。先完成分析；
- 分析结束时，在**正文里写出完整的 plan JSON 草稿**（按下面的结构，含全部
  required 字段），作为提交内容；此时不要尝试调用 submit（工具还未提供）；
- 随后系统会自动**追加一轮并提供 `submit_plan` 工具**：把上面的草稿
  **原样**填入工具的 input_schema（表达式、符号、单位、目标值都不要重算或
  改写）。纯文本回答不计入结果。

结构：
{{
 "features": [
   {{"name":"你给这个现象起的名字",
     "expr": {{"op":"...","curve":"<页能力表里的真实曲线名>", ...}},
     "where":"在哪个 Vgs / Vds 区间看得见",
     "note":"用文字补充：数值量级、随 Vgs/Vds 怎么变、符合先验第几条",
     "valid_range": [lo, hi],
     "why_range": "范围的来源：物理极限 / 定义域 / 数据量级；无边界填 null"}}
 ],
 // 可选快捷写法（二选一，代替 expr）：
 //   {{"template":"ss_window","page":{{"role":"transfer","bias":"vd","pick":"high"}}}}
 // 曲线名必须取自页能力表；坐标/目标必须落在该页量程内。
 "feature_to_param": [{{"feature":"features 里的 name","params":["..."],"why":"...","confidence":"high|medium|low"}}],
 "stage_order": [["param1","param2"], ["param3"], ...],
 "param_bounds": [
   {{"param":"voff","nominal":-2.99,"lo":-3.2,"hi":-2.6,
     "why":"由数据辨识的阈值 −2.99，考虑 DIBL 与测量误差给 ±0.3 V 余量"}}
 ],
 "objective": {{
   "err_weight": 1.0,
   "terms": [{{"feature":"features 里的 name","target":0.406,"weight":0.6}}]
 }},
 "guardrails": [
   {{"feature":"features 里的 name",
     "rule": {{"type":"max_drift","tol":0.15}},
     "severity":"hard",
     "weight":1.0,
     "why":"为什么这个量不能退化"}}
 ],
 "switches": {{"rdsmod":0或1,"shmod":0或1,"trapmod":0/1/2,"gatemod":0或1,"fp1mod":0}},
 "converged_pct": 0.01,
 "metric_reading": [
   {{"metric":"norm|proj|reach|cos",
     "expect":"在这批数据上你预期它什么水平 / 哪个参数可能贴边 / 哪两组可能共线",
     "confidence":"high|medium|low"}}
 ]
}}

【思考策略 · 重要（本次请求）】
- 思考预算约 **3 万 token**（硬上限 65536，正文 JSON 至少预留 1.5 万；
  **接近上限时立即停止思考、优先输出完整草稿**）。
  请把思考控制在预算内：聚焦本数据的关键判断（域/开关/特征/阶段表），
  用要点推进，不要展开与决策无关的推导。
- 允许引用工具返回方程的**关键结论**（如 "SS≈59.5·(1+NFACTOR)，所以 nfactor≈SS/59.5−1"），
  但**不要整段抄写方程或参数目录原文**——内容本来就在你的上下文里，
  复述不产生新信息，只会耗尽预算。
- **不要在思考中做多轮手工数值试值**（代入超过 2 次仍未收敛即停止）：
  参数的精确反推由代码的 init 步骤负责（恒流法 / DIBL 拟合 / gm 反推等），
  你只需给出量级判断与合理范围。
- 得出全部判断后，**在本轮正文输出完整的 plan JSON 草稿**，然后结束本轮；
  系统会追加提交轮，要求你把草稿原样提交。不要反复自我确认
  （如重复 "double-check / final answer"），一次复查即可。

再强调一次：**你的思考（reasoning）必须用 __LANG__ 写**，参数名、曲线名、JSON 字段名保留英文。"""),
])

# plan 的提交工具：结果格式由 input_schema 强制（required 字段缺失时模型需重填）。
# thinking 与强制 tool_choice 不兼容，强制提交轮由 _ask_with_tools 关闭 thinking。
try:
    from agentic_pkg.feature_templates import TEMPLATES as _TEMPLATES
    _TPL_ENUM = sorted(n for n, s in _TEMPLATES.items()
                       if not s.get("legacy")) + ["custom"]
except Exception:
    _TPL_ENUM = ["dibl_frac", "ratio_frac", "rollback_frac",
                 "slope_at_frac", "ss_window", "vth_frac", "custom"]

# 页选择器：固定字段（不允许动态键）
_PAGE_SELECTOR_SCHEMA = {
    "type": "object",
    "properties": {
        "role": {"type": "string",
                 "enum": ["transfer", "output", "ig", "cv_vgs", "cv_vds",
                          "s", "pulse"]},
        "bias": {"type": "string", "enum": ["vd", "vg"],
                 "description": "transfer/cv: vd; output: vg（按固定偏置选页）"},
        "pick": {"type": "string",
                 "enum": ["low", "high", "min_abs", "max_abs", "value"],
                 "description": "选择偏置：low/high/min_abs/max_abs，或 value 配 value 字段"},
        "value": {"type": "number",
                  "description": "pick=value 时的具体偏置数值"},
    },
    "required": ["role"],
}

PLAN_SUBMIT_TOOL = {
    "name": "submit_plan",
    "description": (
        "Submit the final parameter-extraction plan. This tool call IS the answer; "
        "fill every required field. Free-text JSON is not accepted."),
    "input_schema": {
        "type": "object",
        "properties": {
            "features": {
                "type": "array", "minItems": 1,
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "template": {"type": "string", "enum": _TPL_ENUM},
                        "page": _PAGE_SELECTOR_SCHEMA,
                        "page_low": _PAGE_SELECTOR_SCHEMA,
                        "page_high": _PAGE_SELECTOR_SCHEMA,
                        "window": {"type": "array",
                                   "items": {"type": "number"},
                                   "minItems": 2, "maxItems": 2},
                        "frac": {"type": "number"},
                        "frac_hi": {"type": "number"},
                        "frac_lo": {"type": "number"},
                        "x_peak_frac": {"type": "number"},
                        "x_end_frac": {"type": "number"},
                        "x_num_frac": {"type": "number"},
                        "x_den_frac": {"type": "number"},
                        "x_frac": {"type": "number"},
                        "expr": {"type": "object",
                                 "description": "Free feature-expression tree (primary form)"},
                        "where": {"type": "string"},
                        "note": {"type": "string"},
                        "valid_range": {"type": "array",
                                        "items": {"type": ["number", "null"]},
                                        "minItems": 2, "maxItems": 2},
                        "why_range": {"type": "string"},
                    },
                    "required": ["name"],
                },
            },
            "feature_to_param": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "feature": {"type": "string"},
                        "params": {"type": "array", "items": {"type": "string"}},
                        "why": {"type": "string"},
                        "confidence": {"type": "string",
                                       "enum": ["high", "medium", "low"]},
                    },
                    "required": ["feature", "params"],
                },
            },
            "stage_order": {
                "type": "array", "minItems": 1,
                "items": {"type": "array", "items": {"type": "string"}},
            },
            "param_bounds": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "param": {"type": "string"},
                        "nominal": {"type": "number"},
                        "lo": {"type": "number"},
                        "hi": {"type": "number"},
                        "why": {"type": "string"},
                    },
                    "required": ["param", "nominal", "lo", "hi"],
                },
            },
            "objective": {
                "type": "object",
                "properties": {
                    "err_weight": {"type": "number"},
                    "terms": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "feature": {"type": "string"},
                                "target": {"type": "number"},
                                "weight": {"type": "number"},
                            },
                            "required": ["feature", "target", "weight"],
                        },
                    },
                },
                "required": ["terms"],
            },
            "guardrails": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "feature": {"type": "string"},
                        "rule": {"type": "object"},
                        "severity": {"type": "string"},
                        "weight": {"type": "number"},
                        "why": {"type": "string"},
                    },
                    "required": ["feature", "rule"],
                },
            },
            "switches": {
                "type": "object",
                "properties": {
                    "rdsmod": {"type": "integer"},
                    "shmod": {"type": "integer"},
                    "trapmod": {"type": "integer"},
                    "gatemod": {"type": "integer"},
                    "fp1mod": {"type": "integer"},
                },
                "required": ["rdsmod", "shmod", "trapmod", "gatemod", "fp1mod"],
            },
            "converged_pct": {"type": "number"},
            "metric_reading": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "metric": {"type": "string",
                                   "enum": ["norm", "proj", "reach", "cos"]},
                        "expect": {"type": "string"},
                        "confidence": {"type": "string",
                                       "enum": ["high", "medium", "low"]},
                    },
                    "required": ["metric", "expect"],
                },
            },
        },
        "required": ["features", "feature_to_param", "stage_order", "param_bounds",
                     "objective", "guardrails", "switches"],
    },
}

PICK_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是 GaN HEMT 提参的参数挑选器。J 矩阵给出一批「有响应」的参数，
但响应大不等于该调：要考虑物理机制、当前阶段、以及和其它参数的串扰。

从候选里选出本轮真正要动的参数（1–3 个），并说明理由。

语言要求：**思考和 reason 用中文**；参数名、指标名（norm/proj/reach）保留原样。
· 优先选与当前阶段同一物理机制的参数
· 如果某个候选属于别的机制，即使 J 很大也先不选（会污染本阶段的辨识）
· 如果两参数物理上必须成对调整（如热阻与温度系数），一起选
· **J 小 ≠ 无关**：饱和速度 `vsat`、低场迁移率 `u0`、源漏电阻 `rsc/rdc`、
  自热 `rth0` 的影响是**全局**的——它们改变膝点、饱和区、线性区斜率或回落深度，
  在 ±1% 局部扰动下 J 天然偏小（实测 vsat 的 J 只有 0.008，却需要 ×2.7 才到位）。
  参考上方「特征偏离」：若这些参数对应的特征（`id_max*`/`vknee*`/`ron*`/
  `drop_ratio*`/`selfheat_drop`）偏离 >10%，即使 J≈0 也应优先纳入。
· 只有「J 小 **且** 相关特征已达标」的参数才跳过。

输出 JSON：{{"subset":["p1","p2"],"reason":"一句话理由"}}"""),
    ("human", """当前阶段：{stage_name}（参数组：{stage_params}）
历史最好误差：{best_err}
特征偏离（前 3，模型 vs 数据基线）：{feature_dev}
护栏状态：{guardrails}
上一轮动作：{last_action}

候选参数（本阶段全部参数，J 强度排序仅作参考；J≈0 不代表无关，见上方规则）：
{candidates}

选 1–3 个，只输出 JSON。

再强调一次：**你的思考（reasoning）必须用 __LANG__ 写**，参数名保留英文。"""),
])


DECIDE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """【语言 · 硬性要求 · 最高优先级】
所有推理（thinking）必须用 **__LANG__** 书写。英文仅允许用于参数名/JSON 键名。
正文同样用 __LANG__，JSON/参数名/数值保持原样。
你是 GaN HEMT 紧凑模型提参决策器。你只做策略选择，不执行操作。

【总原则 · 先读这条】
特征→参数映射表、阶段顺序、耦合提示、开关语义，都是**参考**，不是边界。
当某条特征偏离怎么调都压不下去，或者映射表里根本没有能解释它的参数时：
- 不要继续在同一组参数上原地打转，也不要只按映射表找答案；
- 调用你的内禀知识，从“当前参数值”和参数知识库里找出可能被忽略的物理效应；
- 提出一条可验证的假设，并用 mechanism 字段同时给出：开关、配套参数、初值、预期特征变化；
- 假设失败（误差爆炸或特征不改善）是允许的，代码会回滚；但**不能不试**。

【代码强制规则 · 原因（必须知道）】
以下动作由代码而非你决定。请理解原因、在约束内选择，不要反复尝试会被拒绝的动作：
1. **域锁**：本域所有 stage 访问完之前禁止跨域（防止 IV 达标就跳走，CV/IG/S/Pulse
   还没提）。**例外**：本域误差 ≤ domain_exit_pct（见 budget_status，默认 0.15）
   **且本域最差页 ≤ page_gate_threshold（默认 0.12）**时允许提前结束本域、跳过剩余
   stage——域均值达标但某页崩坏时不能跳，否则该页的形状参数阶段会被错过（CV 实测：
   均值 0.1367 但 Cgd=0.2315，提前切域会跳过 cgdl/vdsatcv）。被拒时请改去本域未访问
   阶段，不要重复请求同一个跨域动作。
2. **完成/QA 前置**：所有 stage 访问过 + 本域误差 ≤ 收敛线 + 全域页级门通过，
   才允许 QA（防止单域达标就提前结束）。注意：域锁的提前结束（≤domain_exit_pct）
   只影响「切到下一域」，**不降低 QA 门槛**。
3. **覆盖率兜底**：连续 flat≥2 时，代码可能把你的动作改成「score 最高的未访问
   stage」。若不同意，请在 reason 里明确写你要回访的 stage 与依据；执行回执会告诉你
   实际落点。
4. **探针范围**：初模/域内阶段，机制探测只测当前域（其它域参数未拟合，误差没有
   参考意义）；联调/refine 才全域。
5. **固定参数/锁定开关**：fixed_params / fixed_switches 是最高优先级配置，
   不可改、不排阶段（见 3c）。
6. **预算**：见 budget_status；超限的 mechanism/reinit/rollback/qa 会被拒绝。
7. **未访问候选里 score=0 的组也可能是必要步骤**（例如 ua/ns0acc 没有特征映射），
   不要因为它没有分数就忽略——域完成需要所有 stage 访问过。
8. **最优解口径**：A/B 初模（IV/IG/CV）只按**本域**最优比较与回滚；
   交叉验证、联调、refine、S/Pulse 同时看**全局估计**（各域误差均值）与**本域**。
   不要拿本域 err 与另一域的历史最优直接比大小——IV 0.11 与 CV 0.64 只是
   口径不同。本域最优见 `best_by_domain`，全局最优见 `best_global_err`。

【可以查方程 · 不确定时先查】
你有一个工具 get_equations(params)，按参数名返回：该参数所在的方程（带 asmhemt.va
行号）、影响的曲线特征（affects）、以及与之强耦合的参数（couples）。
以下情况**先查再决策**：
- 不确定某参数该往哪个方向调、或该调多少量级；
- 怀疑两个参数共线/互相补偿（如 u0 与 rsc、eta0 与 vdscale、rth0 与 ute）；
- 想把两个不同 stage 的参数联合调整——先查 couples，确认它们确实出现在同一条方程里。
工具返回的是模型方程事实，不替代你的判断；查完再输出最终 JSON。

【估计口径 · 必须遵守】
任何参数估计（companion_params、大跳值、目标值）都必须基于**数据侧**的
电流 / 电压 / 电容 / 温度计算。模型当前输出只能回答“现在差多少”，
**不能用来反推“参数应该等于多少”**。
例：算 rth0 用数据在最高 Vds 的 Id 与功率（P=Id·Vds），不能用模型当前 Id——
否则 rth0 会按模型电流的偏差同比例估偏（电流偏小多少，rth0 就偏大多少）。

语言要求：**思考过程用中文**；参数名、阶段名、指标名（norm/proj/reach/verdict）、
JSON 字段名原样保留英文。JSON 中的 reason / evidence / diagnosis 三个字段用中文写。

优化目标（来自 plan.objective，与搜索打分同源；err_weight 是纯误差的权重，
特征偏差按 terms 里的 weight 逐项加权）：{objective}
阶段编号（严格按此表理解，不要自行推断；该表与实际调参顺序一致）：
{stage_table}
规则：
- 阶段名以顶部阶段表为准，**不要使用表里不存在的阶段名**。
- 若 plan 定义的 hard 护栏被违反，不得选择 finish；应继续调整，
  或换到能修正该特征的参数组（具体哪一组，由你看 J 指标决定）。
- 只有护栏全部通过、且继续调参收益很小时，才考虑 finish。

verdict 是代码根据误差变化判定的（improved / flat / worse），不是你的自评。
引用历史时优先看 verdict=worse 的那几轮，避免重复同样的调整。
⚠️ **flat ≠ 参数无效**。flat（误差变化 <1%）有三种可能，动作不同：
  1. **步长太小**：参数需要 2 倍以上移动，而每步只有约 10%。
     → 用 mechanism.companion_params 直接给目标值（如 rth0 25→8、ute −0.5→−1.5）。
  2. **参数饱和**：已进入平台或贴边界（reach 小、J norm≈0）。
     → 换工作区（如 bdosi→小值、cgdl→非零）或换参数。
  3. **工作点漂移**：别的参数把工作点推到了它不生效的区域（如 u0 太小时 nfactor 无响应）。
     → 先修量级参数（u0/voff），再回访本参数。
  切组之前先判断属于哪一种；若判断是第 1 类，优先大跳而不是换组。

- **跨阶段共线**：若 get_equations 显示两个参数在 couples 里互为对方、且它们分属
  不同阶段，可用 custom_stage 临时合成一个阶段联合搜索：
  `{{"custom_stage": {{"params": ["u0","rsc"], "reason": "Ids/Vdsat 方程里 u0 与 Rsource 串联耦合"}}}}`
  每套题最多 3 次；被现有阶段覆盖的组合会被忽略。用它替代「在同一组里反复小步」。

- **阶段表修正**（revise_stage_order）：当你从数据事实/诊断发现现有阶段表
  有结构性缺口时——例如栅流折返段需要 Igd 参数、某域的数据页没有被任何阶段
  覆盖、或两组参数域归属错误——可以提交一份新的阶段表：
  `{{"action":"revise_stage_order","stage_order":[["voff","nfactor"],{{"params":["igddio","njgd"],"domain":"iv"}}],"reason":"..."}}`
  代码会：过滤固定/无效参数、去重、按阶段签名迁移已访问记录，然后从新表
  重新走；预算 2 次，被拒绝时按回执调整，不要重复提交同一张表。

{metric_hint}

【思考策略 · 重要（本次请求）】
- 思考预算约 **5 万 token**（硬上限 65536，正文 JSON 另留余量）。
  本阶段允许深度诊断（残差形态/共线/机制），但要求**结论导向**：
  每个判断落到一个具体动作候选，不要发散。
- 允许引用方程/参数库返回的**关键结论**，**不要整段抄写原文**——
  内容已在你的上下文里，复述不产生新信息。
- 得出动作所需的判断后**立即输出 JSON**；不要反复自我确认。

只输出 JSON，不要解释。"""),
    ("human", """当前阶段编号={stage}（名称={stage_name}）｜当前层级={layer}
（L1=stage 小回环：continue/switch_group/rollback/reinit，或 revise_stage_order 修整阶段表；
  L2=域中回环：本域 stage 已走完，由域级动作接管（切域/回访/交叉验证）；
  L3=全局大回环：所有域完成，只做 refine/finish/QA）
聚合误差={err}（⚠️ 口径=(RMS+MAX)/2，是官方 RMS% 的**上界**；官方
  Curve_RMSE_normalized 只取 QA 报告的 RMS%。err > 10% 不代表未达标，
  判断达标看 qa 节点的 RMS%；err 的作用是保守地同时压住最差点；A/B 阶段这是**本域**误差）
IV 负电流段已忽略：Id 类曲线中数据或模型任一侧为负的点不参与误差与特征
  （负电流由漏端 Igd 决定，IG 未标定时模型在正栅压会折返为负，这部分由 IG 阶段负责）。
  IG 域（Ig-Vg）的负栅流仍参与拟合。不要为了把 Id 负段拉正而牺牲正电流段。
历史最好误差={best_err}（初模=本域最优；跨域联调后=全域估计（各域均值））
本域最优记录={best_by_domain}
全局最优（各域均值口径）={best_global_err}
目标函数 loss={loss}（**越小越好**；误差 + 特征加权。与 err 不同：
  特征改善时 loss 会降，而 err 可能升——两者方向不一致是正常的。
  ⚠️ 目标函数可能在运行中修订（plan.objective.revision）；跨修订的 loss
  不可比，比较历史点时请用 err）
特征偏离（模型 vs 数据基线，dev 从大到小前 5；params 是 plan 映射的候选参数）：
{feature_dev}
偏离特征的机制提示（来自方程库，用于归因；不是硬规则）：
{mechanism_hints}
形状定义（每个特征的取点位置与含义；**比值型 ≠ 深度型，不要按名字猜**）：
{feature_defs}
参数合理区间（plan 依数据估计的「值得搜哪里」，大跳/companion_params 应落在这里）：
{param_bounds}
（⚠️ 越界不是禁止，但必须在 reason 里说明为什么先验窗口不够；代码只按模型定义域夹持。）
耦合组体检（扫描结果；effective=false 的组不要在本阶段尝试）：
{coupling_scan}
分页误差={per_page}
页级诊断（r13/r23：聚合误差会掩盖单页崩坏；worst 是最差页，delta_3r 是 3 轮变化，
  worsening=在恶化，hint_params/hint_stage 是可能主导该页的参数与阶段；
  page_gate.violating 是超过阈值的页。
  **resid 是残差形态**：mean_rel 带符号（>0 模型偏高），
  shape=offset_high/offset_low（整条同号 → 平台/电平参数）、
  alternating（正负交替 → 形状/拐点参数）、mixed（两者都有）。
  **最差页必须单独分析**：先看 resid.shape 判断是“整体偏移”还是“形状/拐点”，
  再决定调平台参数还是形状参数；不要只看聚合误差，也不要把平均改善当成最差页改善。
  某页显著最差且持续恶化时，优先针对其 hint_stage 调参
  （必要时 switch_group/custom_stage））：
{page_diagnostics}
域误差（按 iv/cv/s/pulse 分组的页误差平均）={domain_errors}
域级诊断（r24：每域 avg/最差页/残差形态/页级门 + worst_domain/second_worst/gap；
  **联调/联合微调时先单独分析 worst_domain**：看其 worst_page 的残差形态
  （offset→平台参数，alternating→形状/拐点），再决定是否在回访预算内优先回访；
  回访前检查 second_worst 是否会被拖坏）：
{domain_diagnostics}
跨域回检（进入新域后旧域误差对比基线；非空说明跨域恶化，优先修恶化域）：
{domain_feedback}
S/Pulse 溯源提示（r35：S 的偏差常来自 IV/CV 未收敛；先看这里再决定是否回访）：
{s_root_cause}
分页误差历史（最近 5 轮；看每页在变好还是变差）：
{per_page_history}
曲线对比（误差最大的 2 页，0.5V 步长，数据 vs 模型；用来看形状，不要只看 SS 数字猜方向）：
{curve_compare}
模型特征值={shape}
曲线覆盖={curve_coverage}
（n_data=数据侧曲线数，n_model=模型侧曲线数，missing=数据有但模型没仿真的曲线。
  特征值为 null 且它引用的曲线在 missing 里，说明是【曲线不存在】，
  不是表达式写错，也不是曲线本身异常。）
栅流折返={ig_foldback}
（数据侧检测：Id-Vg 正栅压段峰值后回落/变负，由栅二极管分流（Id=I_channel−Igd）。
  这份数据是**固定事实**：该段残差不要用 voff/u0/vsat 去补偿；先保证 gatemod=1
  与 IG 参数（njgs/igsdio/njgd/igddio），折返点附近的数据点不要用于 u0/gm/阈值拟合。）
IG 对数误差={ig_metrics}
（逐条 IG 曲线的对数域相对误差；IG 跨多个数量级，线性误差会被大电流点主导，
  判断 IG 形状/斜率是否改善时看这个指标。）

历史误差={history}

最近决策（verdict 由代码根据误差变化判定）：
{recent_decisions}

失败尝试（verdict=worse/flat，含当时的参数值；不要重复同样的方向）：
{failed_attempts}

配套参数探测被拒（r14：LLM 给了机制假设 + 配套参数初值，代码在应用前做了
  4 方向×2 尺度探测；probe_gain≤0 表示**该假设方向整体是坏的**，代码没有应用它。
  **不要原样重复同一个假设/同一组初值**——换方向（如反向、换参数、换开关）或换路径）：
{probe_rejected}

上一轮决定（结果待下一轮验证）：
{pending_decision}

执行回执（你请求的动作 vs 代码实际执行；overrides 非空说明指令被代码改写）：
{execution_receipt}
（⚠️ 先看 round：它标明了这条回执来自第几轮——机制试验会连续跑多轮探索，
  你读到回执时可能已经过去好几轮，中间那些轮次没有单独立决策记录，
  只体现在 history / per_page_history / param_trail 里。
  overrides 非空时：当前状态反映的是「代码实际执行的路径」，不是你请求的那条。
  不要把被覆盖的结果当成你的假设失败，也不要为它编物理因果。）

开局归纳的数据特征（plan.signature）={plan_signature}
开局的特征→参数映射（plan.feature_to_param）={feature_map}
开局对 J 指标的预期（plan.metric_reading）={metric_reading}
收敛线={converged_pct}（聚合误差=(RMS+MAX)/2 低于它即可结束搜索；
  这是保守判据——官方只看 RMS，故收敛线可略高于官方 10% 目标）
{budget_status}
当前参数值={params}
锁定参数（不可调）={fixed_params}
  这是配置锁定的模型参数，优先级最高：不得出现在 custom_stage / reinit /
  mechanism.companion_params 里（代码会拒绝），也不能建议修改。
  先按它们的含义理解曲线——哪些行为由固定量决定、哪些参数才是自由的。
参数轨迹（每参数最近 5 个不同值，括号里是阶段名；避免重复摆动）：
{param_trail}
（数值单位见参数目录。⚠️ `vsat`/`vsatfp*` 是 m/s，`vsataccs` 是 cm/s，
  两者不能按数值直接比较；换算时先统一。）
当前效应开关={switches}
锁定开关（不可改）={fixed_switches}
  这些开关由配置锁定，优先级最高：switch_change 不得包含它们（代码会忽略），
  也不能建议修改。锁定开启的效应由对应参数组承担误差，而不是靠关掉效应回避。
（is_switch 参数。如果某个物理效应在当前数据里**确有证据**但开关是关的，
  或某个开关明显开错了，可以输出 "switch_change": {{"shmod": 1}} 直接改；
  代码会应用后重新测量一轮。这不是常规动作，只在确认开关选错时用。
  常见开关语义（**参考，不是锁死**；改之前请先对照参数知识库的 desc）：
    gatemod   = 栅电流模型（Igs/Igd），**不是** QME/量子电容开关
    rgatemod  = 栅电阻
    rdsmod    = 源/漏串联电阻
    shmod     = 自热
    trapmod   = 陷阱
    fp1–4mod  = 场板
  如果数据证据表明某个开关确实选错，仍然可以改；但 reason 必须引用
  知识库 desc 或具体数据现象，不能只凭参数名猜。
  允许提出表外假设（例如怀疑场板/陷阱/其他效应）并用 switch_change 验证；
  代码会应用并重新测量。若误差爆炸，下一轮应回滚该开关，并记录假设失败。）

最近一次 fit 实际优化的参数={selected}
最近一次 fit 动作={last_action}
（⚠️ 机制试验的探索轮也会更新这两项：若有试验在进行/刚结束，这里可能是试验的
  某一轮探索，不一定是你在上一次决策里直接指定的参数组。决策记忆见上面
  recent_decisions 里的 trial_explore / trial_rollback 条目。）
（其中 search 字段：accepted=被接受的试探及方向（loose=true 表示在 5% 容忍带内
  临时接受），rejected=被拒次数，step_halved=步长减半次数，
  combo=组合步尝试/接受次数，tradeoffs=**特征更接近目标但 loss 被小幅拖累
  而未接受的试探**——这类方向不要放弃，可考虑用 mechanism 大跳一次跨过去。）
J 指标={jac_summary}
说明（J 的细节与局限；这些是该组计算 J 时的快照，不是当前值）：
- norm：‖∂输出/∂参数‖，该参数对整体输出的局部灵敏度。
- proj：Jᵀr 投影；正=增大该参数能减小残差，负=应减小。只在局部可信。
- reach：参数在当前边界内还能移动的相对幅度；>100% 表示离边界很远。
- cos：参数列之间的余弦；接近 1 说明两者在数据上几乎不可区分（共线），
  应联合调或只调一个。
- **局限**：J 是中心差分的局部斜率。对「需要数量级移动」的参数
  （如 nfactor 0.5→1.2）会接近 0，**不能据此判无效**；也看不出两个参数
  互相补偿的方向（零空间，如 voff 与 u0 的差值方向）。
- 若某特征偏离很大而对应参数 J≈0，优先怀疑：工作点漂移 / 参数饱和 / 开关未开，
  而不是「这个参数没用」。
- 未出现的组说明它用了形状驱动，没有算 J —— 不要用别的组的数据替它推断。

初值健康度（代码计算；与具体参数无关，只描述模型离数据多远）：
{init_health}
（id_ratio/cap_ratio：模型/数据关键量比；jac_max：J 最大范数；err_sens：参数移动后
  误差相对变化；nan_views：误差为 nan 的视图数；reinit 已用次数见末尾）

停滞证据（代码计算；用于判断是否该换路。注意：当连续 flat≥2 且存在
  未访问候选时，代码会做覆盖率兜底，切到 score 最高的未访问 stage）：
{stagnation}
（若 J全零/连续 flat/指纹重复 且存在未访问阶段，说明当前组可能卡住；
  是否 switch_group、回到哪个阶段由你判断。注意：高偏离特征对应的阶段即使
  耦合 delta 小，也可能是「需要数量级移动」而非「参数无效」。）

护栏状态（代码求值；violated 表示已越线，unevaluated 表示当前无法算）：
{guardrails}

### reinit 的定位（先读这段）
- 它是「初值候选重选」，**不是重新开始**：plan、历史、已测的 J、护栏结果都保留，只换起点。
- 与 init 的区别：init 在流程开端自动辨识；reinit 是你在运行中判断「初值不可用」后主动发起。
- 与 rollback 的区别：rollback 回到历史最好点；reinit 换一条起点，历史保留。
- 它不是 reset：不清空历史、不重置阶段、不重新 plan、不改开关（开关用 switch_change）。
- **有限资源，次数见上方「预算与剩余资源」**；用完后只能靠 rollback/continue
  在现有参数空间里解决。

### 什么时候允许 reinit
同时满足：
1. 健康度显示模型偏离过远：量级比 >10 或 <0.1，或 jac_max≈0，或 err_sens<1%；
2. 已试过 rollback / switch_group，仍然没有梯度；
3. 判断根因是「初值本身」，而不是开关选错/数据缺失/某个参数贴边。
不要 reinit：还有明确改善方向、只是参数贴边、视图或数据异常（先报告）。

### reinit 输出
{{"action":"reinit","reason":"为什么当前初值不可用",
  "init_params":{{"参数名":数值,...}},
  "init_rationale":"引用数据特征或公式，说明这组值为什么能回到数据量级"}}
参数名/值必须在参数目录与定义域内；不要经验值，要给按这批数据反推的估计。
代码会校验后重跑候选评估并重新进入 fit；次数见上方预算块。

可选 action: continue（进入下一阶段）/ switch_group（跳到 target_stage）/
rollback（回退）/ reinit（重选初值，带 init_params）/ finish（结束进入 QA）。
输出 JSON: {{"action":"...","target_stage":"...","reason":"...","evidence":"引用上面的具体数字",
          "diagnosis":"当前误差主要由哪一页 / 哪个物理机制贡献（引用 per_page 与 shape）",
          "switch_change":{{"参数名":0或1}},
          "mechanism":{{"hypothesis":"一句话物理假设",
                        "switch_change":{{"开关名":0/1/2}},
                        "companion_params":{{"参数名":初值}},
                        "expectation":"预期哪个特征/分页怎么变"}}}}
（switch_change 可选：只在确认效应开关选错时给；给了之后代码会应用并重新测量。
  mechanism 可选：当映射表解释不了、或调参无效时使用。companion_params 必须给出
  **能让该效应进入工作区**的初值（例：开 fp1mod 时 vofffp1 要落在扫描栅压内；
  用 QME 时 bdosi/qm0i 要让 T0 不饱和）。代码会先应用这些初值，再给最多 5 轮
  联合探索；误差爆炸且探索无效则自动回滚开关与参数。
  **不涉及开关时也可以用**：当某参数需要 2 倍以上移动、而搜索步长（约 10%）
  摸不到时（如 rth0 25→120、ute -0.5→-1.8、nfactor 0.5→1.2），
  直接把目标值放进 companion_params；代码会应用后探索 5 轮，失败回滚。
  这比用局部小步爬更快，也不污染历史最优。）

再强调一次：**你的思考（reasoning）必须用 __LANG__ 写**，参数名、指标名、JSON 字段名保留英文。"""),
])


# ── 语言选择：AGENTIC_GAN_PROMPT_LANG=zh（默认）| en ──
# 同时决定「提示词语言」与「思考语言」；中文模板的 __LANG__ 填简体中文，
# 英文模板填 English。
_LANG = os.environ.get("AGENTIC_GAN_PROMPT_LANG", "zh").strip().lower()
if _LANG == "en":
    try:
        from agentic_pkg.prompts_en import (  # noqa: F401,F811
            PLAN_PROMPT, PICK_PROMPT, DECIDE_PROMPT, DECIDE_METRIC_HINT)
    except Exception:
        _LANG = "zh"
_LANG_NAME = {"zh": "简体中文", "en": "English"}.get(_LANG, "简体中文")


def _bind_lang(tpl):
    """把模板中的 __LANG__ 替换为当前语言名。"""
    from langchain_core.prompts import ChatPromptTemplate
    msgs = []
    for m in tpl.messages:
        role = "system" if "System" in type(m).__name__ else "human"
        msgs.append((role, m.prompt.template.replace("__LANG__", _LANG_NAME)))
    return ChatPromptTemplate.from_messages(msgs)


PLAN_PROMPT = _bind_lang(PLAN_PROMPT)
PICK_PROMPT = _bind_lang(PICK_PROMPT)
DECIDE_PROMPT = _bind_lang(DECIDE_PROMPT)
DECIDE_METRIC_HINT = DECIDE_METRIC_HINT.replace("__LANG__", _LANG_NAME)
