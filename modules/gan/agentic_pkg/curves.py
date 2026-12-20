# -*- coding: utf-8 -*-
"""曲线解析与官方口径 RMS（从 agentic_gan.py 拆出，行为不变）。"""
from __future__ import annotations

import math
import re

def parse_error(eg: str) -> tuple[float | None, dict]:
    """解析 get_view_group_error 文本 → (聚合, {页: 误差})。

    ⚠️ 口径：MeQLab 的 `get_view_group_error` 返回的单视图 error 是
    **（RMS% + MAX%）/ 2**，不是官方评分的 RMS%。官方
    `Curve_RMSE_normalized` 取 QA 报告里的 **RMS%**（11-02 Q11）。
    实测核对（2026-11-04）：Id_Vgs@10 RMS=11.9/MAX=24.2 → 18.05%，
    与 get_view_group_error 的 0.181 逐位一致。

    因此这里返回的 err 是**上界**（err ≥ RMS）：
    - 用 err 做搜索目标是保守的（同时压 MAX）；
    - 但「err ≤ 10%」是达标充分条件，不是必要条件——
      不要因为 err > 10% 就判定未达标，必须看 QA 报告的 RMS%。

    视图名形如 `(Cgs)Cgs_Vgs@vds=10.0@NMOS(W=1200 L=0.25 T=25.00)`：
    括号里是页名，后面是偏置。key 用「页名@偏置」而不是写死 id_vd ——
    否则 CV 的 Cgs@vds=10 会和 IV 的 Id_Vg@vds=10 撞在同一个 key 上。
    """
    m = re.search(r"聚合误差：([\d.eE+-]+)", eg)
    agg = float(m.group(1)) if m else None
    per = {}
    for k, v in re.findall(r"-\s+(.+?):\s*error=([\d.eE+-]+)", eg):
        page = (re.search(r"^\s*\(([^)]+)\)", k) or [None, None])[1]
        parts = [page] if page else []
        mv = re.search(r"vds=([\d.]+)", k)
        if mv:
            parts.append(f"vds={float(mv.group(1)):g}")
        mf = re.search(r"freq=([\d.]+)", k, re.I)
        if mf:
            parts.append(f"freq={float(mf.group(1)):g}")
        key = "@".join(parts) if parts else "?"
        per[key] = float(v)
    return agg, per

def _pulse_wave_pwl(txt: str) -> tuple[str, str] | None:
    """从 pulse pms 的 y=(Id,vdq,vgq) 提取 Vg/Vd 激励 → PWL 表达式。

    官方 demo 的 PULSE(0.1 1 .../-3 0 ...) 只适用于 demo 数据；部分测试数据的
    pulse 数据是 Vd 10V↔1V、Vg=-1V，固定模板会导致模型与数据时间轴/电平
    完全错位（2012 对照：Id RMS 81.3% → 12.2%）。这里按数据波形生成。
    """
    try:
        ym = re.search(r"y=\(([^)]+)\)", txt)
        if not ym:
            return None
        names = [x.strip() for x in ym.group(1).split(",")]
        cols = {n.lower(): i + 1 for i, n in enumerate(names)}
        ivg = next((cols[k] for k in ("vgq", "vg", "v(g)", "vgs") if k in cols), None)
        ivd = next((cols[k] for k in ("vdq", "vd", "v(d)", "vds") if k in cols), None)
        if ivg is None or ivd is None:
            return None
        rows = []
        for line in txt.splitlines():
            s = line.strip()
            if not s or s.startswith(("//", "{", "*")):
                continue
            q = s.split()
            if len(q) >= 1 + len(names):
                try:
                    rows.append([float(x) for x in q[:1 + len(names)]])
                except ValueError:
                    pass
        if len(rows) < 2:
            return None

        def _pwl(col: int) -> str:
            pts = []
            prev = None
            for i, r in enumerate(rows):
                t, v = float(r[0]), float(r[col])
                if prev is None:
                    pts.append((t, v))
                elif abs(v - prev) > 1e-12:
                    # 阶跃点：补「变化前最后一点」，否则 PWL 会把平台变成斜坡。
                    tp = float(rows[i - 1][0])
                    if not pts or (pts[-1][0], pts[-1][1]) != (tp, prev):
                        pts.append((tp, prev))
                    pts.append((t, v))
                prev = v
            last = (float(rows[-1][0]), float(rows[-1][col]))
            if not pts or (pts[-1][0], pts[-1][1]) != last:
                pts.append(last)
            if len(pts) < 2:
                pts = [(rows[0][0], rows[0][col]), (rows[-1][0], rows[-1][col])]
            if len(pts) > 200:
                step = max(1, len(pts) // 200)
                pts = pts[::step] + [pts[-1]]
            return "PWL(" + " ".join(f"{t:.6e} {v:.6e}" for t, v in pts) + ")"

        return _pwl(ivg), _pwl(ivd)
    except Exception:
        return None

def load_curves(path: str) -> dict:
    """解析可寻址的曲线 → {"id_vd@vgs=0": [(vds, id), ...], ...}。

    支持三种物理域：
      * pms 里的 DC IV   → id_vd@vgs=… / Id_Vg@vds=…
      * pms 里的 CV      → Cgs@vds=… / Cds@vds=… / Cgd@vds=…
      * pms 里的 Pulse IV→ pulse_iv@vds=…@1us
      * Touchstone .s2p  → S11/S21/S12/S22（freq, dB）

    key 的格式与 plan / 护栏表达式里引用的一致。
    """
    if str(path).lower().endswith((".s2p", ".s1p")):
        return load_sparam(path)
    pages, hdr, rows = [], None, []
    try:
        for line in open(path, encoding="utf-8", errors="ignore"):
            s = line.strip()
            if s.startswith("{group="):
                if hdr:
                    pages.append((hdr, rows))
                hdr, rows = s, []
            elif re.match(r"^[-\d.eE+]", s):
                parts = s.split()
                if len(parts) >= 2:
                    rows.append([float(x) for x in parts])
        if hdr:
            pages.append((hdr, rows))
    except Exception:
        return {}

    out = {}
    for h, r in pages:
        if not r:
            continue
        # ── Primarius 原始 group 名（正式数据，2026-11-06）──
        # 旧合成数据用 id_vd / Id_Vg 等自定义组名；正式数据保留厂商命名：
        #   MOS_Id_Vds_Vgs / MOS_Id_Vgs_Vds / Ig_Vg / Cgs|Cgd|Cds(x=Vds,p=Vgs)
        # 按 x/p 声明的轴展开，键沿用 agent 既有口径。
        _xm = re.search(r"\bx=([A-Za-z_]\w*)", h)
        _xv = (_xm.group(1).lower() if _xm else "")
        _pm = re.search(r"p=Vgs\(([^)]*)\)", h)
        _pd = re.search(r"p=Vds\(([^)]*)\)", h)
        _yl = re.search(r"\by=\(([^)]*)\)", h)
        _yn = [x.strip() for x in _yl.group(1).split(",")] if _yl else []

        def _nums(s):
            try:
                return [float(x) for x in s.split(",") if str(x).strip()]
            except ValueError:
                return []

        # ── S 参数（Primarius spar pms，2026-11-06）──
        # {group=spar_mos_swfreq_vgs_vds, port=(d,g),
        #  y=(s11r,s11i,s12r,s12i,s21r,s21i,s22r,s22i), x=freq,
        #  condition=(vgs=1,vds=10,vb=0,vs=0)}
        # 行：freq s11r s11i s12r s12i s21r s21i s22r s22i
        # 派生线性幅度 |Sij|，键带偏置（与 _spar_pages 的条件口径一致）。
        # 之前 load_curves 完全不认 spar → data_curves 没有 S → plan 的
        # domain_profile 缺 s 域，rgatemod 被判为 0、也不排 S 参数组。
        if "group=spar" in h and "s11r" in h:
            _cond = re.search(r"condition=\(([^)]*)\)", h)
            _c = {}
            if _cond:
                for _kv in _cond.group(1).split(","):
                    if "=" in _kv:
                        _k, _v = _kv.split("=", 1)
                        try:
                            _c[_k.strip().lower()] = float(_v)
                        except ValueError:
                            pass
            _suf = ("@" + ";".join(f"{k}={v:g}" for k, v in sorted(_c.items())
                                   if k in ("vgs", "vds"))) if _c else ""
            # MeQLab 视图口径：一页 = 一个偏置，页内 8 条实/虚分量曲线
            # （s11r/s11i/s12r/s12i/s21r/s21i/s22r/s22i），误差按页合并
            # 8 条分量计算（已与参考视图逐点核对）。此前压成
            # |S| 模会掩盖相位误差，与 MeQLab 视图误差对不上。
            for _nm, _i in (("S11", 1), ("S12", 3), ("S21", 5), ("S22", 7)):
                _rp, _ip = [], []
                for row in r:
                    if len(row) > _i + 1:
                        _rp.append((row[0], row[_i]))
                        _ip.append((row[0], row[_i + 1]))
                if len(_rp) >= 2:
                    out[f"{_nm}r{_suf}"] = _rp
                    out[f"{_nm}i{_suf}"] = _ip
            continue

        if "MOS_Id" in h and _xv == "vds" and _pm and _yn and _yn[0] == "Id":
            for _ci, _vg in enumerate(_nums(_pm.group(1))):
                pts = [(row[0], row[_ci + 1]) for row in r if len(row) > _ci + 1]
                if len(pts) >= 2:
                    out[f"id_vd@vgs={_vg:g}"] = pts
            continue
        if "MOS_Id" in h and _xv == "vgs" and _pd and _yn and _yn[0] == "Id":
            for _ci, _vd in enumerate(_nums(_pd.group(1))):
                pts = [(row[0], row[_ci + 1]) for row in r if len(row) > _ci + 1]
                if len(pts) >= 2:
                    out[f"Id@vds={_vd:g}"] = pts
            continue
        if "Ig_Vg" in h and _pd and _yn and _yn[0] == "Ig":
            for _ci, _vd in enumerate(_nums(_pd.group(1))):
                pts = [(row[0], row[_ci + 1]) for row in r if len(row) > _ci + 1]
                if len(pts) >= 2:
                    out[f"Ig@vds={_vd:g}"] = pts
            continue
        _cvn = next((c for c in ("Cgs", "Cgd", "Cds")
                     if re.search(rf"group={c}\b", h)), None)
        if _cvn and _xv == "vds" and _pm:
            for _vg in _nums(_pm.group(1)):
                pts = [(row[0], row[1]) for row in r if len(row) >= 2]
                if len(pts) >= 2:
                    out[f"{_cvn}@vgs={_vg:g}"] = pts
            continue
        if "id_vd" in h:
            m = re.search(r"p=Vgs\(([^)]*)\)", h)
            vgs = [float(x) for x in m.group(1).split(",")] if m else []
            for ci, vg in enumerate(vgs):
                pts = [(row[0], row[ci + 1]) for row in r if len(row) > ci + 1]
                if len(pts) >= 2:
                    out[f"id_vd@vgs={vg:g}"] = pts
        elif "Id_Vg" in h:
            m = re.search(r"vds=(-?[\d.]+)", h)
            vds = float(m.group(1)) if m else None
            pts = [(row[0], row[1]) for row in r if len(row) >= 2]
            if len(pts) >= 2:
                # key 用【y 列名 + 条件】，与模型侧 vm_shape.py 一致。
                # 之前这里用组名（Id_Vg@vds=10），而模型侧用 y 列名（Id@vds=10），
                # 导致 curve_coverage 把 3 条 Id_Vg 全判成「缺失」，
                # 依赖它们的 sub_id/ss_slope/dibl 特征恒为 None（2026-10-30 实测）。
                key = f"Id@vds={vds:g}" if vds is not None else "Id"
                out[key] = pts

        # ── CV ──
        # 标准格式（MeQLab 唯一认的）：每个电容一个 group，两列 Vgs→C
        #   {group=Cgs,y=(Cgs),x=Vgs,p=Vbs(0),condition=(vds=10,...)}
        # 旧格式（本仓库 benchmark 在用，MeQLab 不认）：主头 + 子页 + 三列
        # ── CV ──
        # 优先看 category（MeQLab 认的页类型）；没有 category 时退回按 group 名猜。
        elif (_cv_from_category(h) or any(t in h for t in
                                          ("group=Cgs", "group=Cgd", "group=Cds", "group=CV"))):
            m = re.search(r"vds=([\d.]+)", h)
            if not m:
                continue                      # 主头没有数据行
            vds = float(m.group(1))
            nm = _cv_from_category(h)         # 如 "cgs" / "cgd"；旧格式为 None
            if nm:
                key = {"cgs": "Cgs", "cgd": "Cgd", "cds": "Cds",
                       "cgg": "Cgg", "cgc": "Cgc"}.get(nm, nm.upper())
                pts = [(row[0], row[1]) for row in r if len(row) >= 2]
                if len(pts) >= 2:
                    out[f"{key}@vds={vds:g}"] = pts
            else:
                gname = (re.search(r"group=(\w+)", h) or [None, ""])[1]
                if gname in ("Cgs", "Cgd", "Cds"):
                    pts = [(row[0], row[1]) for row in r if len(row) >= 2]
                    if len(pts) >= 2:
                        out[f"{gname}@vds={vds:g}"] = pts
                else:                         # 旧格式：3 列 Cgs/Cds/Cgd
                    for ci, cn in enumerate(("Cgs", "Cds", "Cgd")):
                        pts = [(row[0], row[ci + 1]) for row in r if len(row) > ci + 1]
                        if len(pts) >= 2:
                            out[f"{cn}@vds={vds:g}"] = pts

        # ── Pulse IV：结构与 Id_Vg 同（x=Vgs, y=Id），多一个脉宽标签 ──
        elif "pulse" in h.lower():
            m_v = re.search(r"vds=(-?[\d.]+)", h)
            m_w = re.search(r"(?:width|pw|us)=([\d.]+)", h, re.I)
            tag = f"@vds={float(m_v.group(1)):g}" if m_v else ""
            if m_w:
                tag += f"@{float(m_w.group(1)):g}us"
            pts = [(row[0], row[1]) for row in r if len(row) >= 2]
            if len(pts) >= 2:
                out[f"pulse_iv{tag}"] = pts
    return out

def build_curve_digest(pms_path: str, max_vgs: int = 6, max_pts: int = 50,
                       max_groups: int = 6) -> str:
    """从 pms 里抽若干条曲线，给 LLM 看原始形状。

    不假设器件类型（IV / CV / Pulse / RF 一视同仁）：
    - 每个 {group=…} 是一个可摘要单元，y 列名从表头取（Cgs / Cgd / Id …）；
    - 组数超过 max_groups 时按索引均匀采样，而不是取前几个 ——
      否则 CV「每页一组」的数据只会看到前几个低偏置页，漏掉其余页与其它电容。
    - 每组内只做点数降采样（max_pts），扫描值全范围均匀取 max_vgs 列。
    """
    import re as _re
    pages = []
    hdr, rows = None, []
    try:
        for line in open(pms_path, encoding="utf-8", errors="ignore"):
            s = line.strip()
            if s.startswith("{group="):
                if hdr:
                    pages.append((hdr, rows))
                hdr, rows = s, []
            elif _re.match(r"^[-\d.eE+]", s):
                p_ = s.split()
                if len(p_) >= 2:
                    rows.append([float(x) for x in p_])
        if hdr:
            pages.append((hdr, rows))
    except Exception:
        return "（读取失败）"

    def _sample(idx_len: int, want: int) -> list:
        if idx_len <= want:
            return list(range(idx_len))
        step = (idx_len - 1) / (want - 1)
        return sorted({int(round(i * step)) for i in range(want)})

    chunks = []
    for h, r in pages:
        if not r:
            continue
        # 不按组名筛：任何「有一个 x 轴 + 一到多列 y」的组都能摘要。
        # 这样 IV / CV / Pulse / 将来的新类型都不用改代码。
        mv = _re.search(r"p=([A-Za-z_]\w*)\(([^)]*)\)", h)
        x_name = (_re.search(r"\bx=([A-Za-z_]\w*)", h) or [None, "x"])[1]
        y_names = [s.strip() for s in (_re.search(r"\by=\(([^)]*)\)", h) or [None, ""])[1].split(",") if s.strip()]
        ncol = len(r[0]) - 1
        if ncol <= 0:
            continue
        # 列标签：优先 p= 声明的扫描值，否则用列索引
        labels = []
        if mv:
            try:
                vals = [float(v) for v in mv.group(2).split(",")]
                labels = [f"{mv.group(1)}={v:g}" for v in vals]
            except ValueError:
                labels = []
        while len(labels) < ncol:
            labels.append(f"col{len(labels)}")
        # 只保留有变化的列
        peaks = []
        for ci in range(ncol):
            col = [row[ci + 1] for row in r if len(row) > ci + 1]
            peaks.append(max((abs(v) for v in col), default=0.0))
        pmax = max(peaks) or 1.0
        # 「列是否有变化」用相对精度判断（除以组内峰值再 round），
        # 不能用绝对位数 round(v, 12) —— 电容数据 1e-13 量级会被抹成 0，
        # 7 个 Cgd 组全被误判成常数列而跳过。
        keep = [ci for ci, pk in enumerate(peaks)
                if pk >= pmax * 0.02
                and len({round((row[ci+1] / pmax), 6) for row in r if len(row) > ci+1}) > 1]
        if not keep:
            continue
        rows_idx = _sample(len(r), max_pts)
        pick = keep if len(keep) <= max_vgs else [keep[i] for i in _sample(len(keep), max_vgs)]
        head = (f"[{y_names[0] if y_names else 'y'}] 组 {h[7:40].split(',')[0]}："
                f"{len(r)} 点 × {len(keep)}/{ncol} 条有效曲线"
                f"（下表为抽样点，{x_name} 与各列逐行对应）")
        # r61：表格化（行=采样点，列=各曲线），避免「x 序列 + y 序列分两行」
        # 让 LLM 手数对齐时错位。
        _hdr = f"  {x_name:>10s} | " + " | ".join(
            f"{labels[ci]:>14s}" for ci in pick)
        body = [_hdr, "  " + "-" * (len(_hdr) - 2)]
        for j in rows_idx:
            cells = [f"{r[j][ci + 1]:>14.4g}" if len(r[j]) > ci + 1 else f"{'—':>14s}"
                     for ci in pick]
            body.append(f"  {r[j][0]:>10g} | " + " | ".join(cells))
        chunks.append((head, body))
    if not chunks:
        return "（没有可摘要的曲线组）"
    # 组数超上限时按索引均匀采样，再按原顺序输出 —— 保证覆盖不同页与不同电容，
    # 而不是「前 N 个组」（CV 每页一组，前几个全是 Cgs@低 Vds）。
    if len(chunks) > max_groups:
        keep = _sample(len(chunks), max_groups)
        chunks = [chunks[i] for i in keep]
    return "\n\n".join(head + "\n" + "\n".join(body) for head, body in chunks)

def _interp(pts, x):
    """线性插值；越界时取端点值。"""
    for i in range(len(pts) - 1):
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        if x1 <= x <= x2:
            return y1 if x2 == x1 else y1 + (y2 - y1) * (x - x1) / (x2 - x1)
    return pts[-1][1] if x > pts[-1][0] else pts[0][1]

def rms_errors_by_page(model_curves, data_curves, floor: float = 1e-30,
                       exclude: tuple = ("cds_",), page_map: dict | None = None) -> dict:
    """官方口径的逐页 RMS%：RMSE(model,data) / max|y_data|（线性域）。

    与 `get_view_group_error` 的 error=(RMS+MAX)/2 不同，这里只算 RMS，
    与 QA 报告的 RMS% 同口径。同一页的多条曲线（如 id_vd 的 16 个 Vgs）
    合并成一组数据点计算，再由调用方对页取平均。

    依赖 save_sim_result 导出的 model_curves；键与数据曲线一致。

    ⚠️ 校准：2026-11-04 实测，本函数结果与 QA 报告 RMS% 呈**恒定比例 ≈0.87**
    （如 id_vd 7.0% vs 8.12%、Id_Vg@10 10.34% vs 11.9%）。偏差来自导出曲线
    与 MeQLab 内部仿真值的细微差异（非点集问题，插值后不变）。
    - 调参用本函数（快，逐点无需跑 QA）；
    - **最终验收/交付以 QA 报告 RMS% 为准**；若需换算，QA ≈ 本值 / 0.87。
    """
    groups = {}          # page -> [(d, m), ...]
    for name, dpts in (data_curves or {}).items():
        mpts = (model_curves or {}).get(name)
        if not mpts or not dpts:
            continue
        # 用数据侧的全部点，模型侧线性插值到这些 x —— QA 也是以数据点为准。
        # 只取交集会让点集随模型网格变化，分母 max|y_data| 偏小。
        # r57：优先数据 pms 的 group 名作为页键；无映射时回退旧规则。
        page = ((page_map or {}).get(name) or _page_of_curve(name))
        g = groups.setdefault(page, [])
        _iv = _is_iv_current(name)
        for x, d in dpts:
            _d, _m = float(d), float(_interp(mpts, float(x)))
            if _iv and (_d < 0.0 or _m < 0.0):
                continue
            g.append((_d, _m))
    out = {}
    for page, pairs in groups.items():
        # 官方 DC 细项的 Cap 只列 Cgd/Cgs/Cgg，**不含 Cds**；而 MeQLab 的
        # Cds 视图与模型定义不一致（误差 5000%+），计入会吞掉整个 err。
        if exclude and any(page.startswith(p) for p in exclude):
            continue
        if len(pairs) < 3:
            continue
        res = [m - d for d, m in pairs]
        mx = max(abs(d) for d, _ in pairs)
        if mx <= floor:
            continue
        rmse = math.sqrt(sum(r * r for r in res) / len(res))
        out[page] = round(rmse / mx, 4)
    return out


def _page_of_curve(name: str) -> str:
    """把曲线键归到 MeQLab 的「页」（QA 视图）粒度。

    id_vd@vgs=…  → id_vd（同一页的多条 Vgs 曲线合并）
    Id@vds=10    → Id_Vg@vds=10
    Cgs@vds=10   → cgs_vds10
    Cgd@vds=10   → cgd_vds10
    """
    n = str(name)
    if n.startswith("id_vd@"):
        return "id_vd"
    if n.startswith("Id@vds="):
        return "Id_Vg@" + n.split("=", 1)[1]
    if n.startswith("Ig@vds="):
        return "Ig_Vg@" + n.split("=", 1)[1]
    # Primarius 原始 CV：固定 Vgs、x=Vds（键 Cgs@vgs=-6）
    if n.startswith(("Cgs@vgs=", "Cgd@vgs=", "Cds@vgs=")):
        return n.split("@", 1)[0].lower()
    if n.startswith("Cgs@"):
        return "cgs_" + n.replace("Cgs@", "").replace("=", "")
    if n.startswith("Cgd@"):
        return "cgd_" + n.replace("Cgd@", "").replace("=", "")
    if n.startswith("Cds@"):
        return "cds_" + n.replace("Cds@", "").replace("=", "")
    # S 分量键（S11r@vds=10;vgs=1 …）：同一偏置的 8 条分量共享一页，
    # 页名与 MeQLab 视图组一致（spar:sp@vgs=..;vds=..）。
    if n.lower().startswith(("s11", "s12", "s21", "s22")) and "@" in n:
        _kv = dict(re.findall(r"(vgs|vds)=([-+0-9.eE]+)", n))
        if "vgs" in _kv and "vds" in _kv:
            return f"spar:sp@vgs={_kv['vgs']};vds={_kv['vds']}"
    return n


def _domain_of_page(name: str) -> str:
    """页名 → 域。页名来自 list_pages/曲线键（小写比较）。"""
    n = str(name or "").lower()
    # r83：栅漏电页独立成域（Ig@vds=… / ig_vg / Ig_Vgs / Ig_Vg）
    if (n.startswith(("ig@", "ig_", "ig("))
            or "ig_vg" in n or "ig_vgs" in n or n.startswith("ig_vg")):
        return "ig"
    if n.startswith(("cgs", "cgd", "cgg", "cds", "cgc", "cgg_")):
        return "cv"
    if "pulse" in n:
        return "pulse"
    # S 曲线键（2026-11-06）：S11@vgs=..;vds=.. / S21@..（load_curves 解析 spar）
    if n.startswith(("s11", "s12", "s21", "s22")):
        return "s"
    # S 页键（r29）：<源>:sp@vgs=..;vds=.. / sp(Sweep) / spar... / Spec_Freq
    if (":sp@" in n or n.startswith("sp@") or ":sp(" in n or "sp(sweep)" in n
            or "spec_freq" in n or n.startswith("spar") or n.startswith("sp_")):
        return "s"
    return "iv"

def _is_iv_current(name: str) -> bool:
    """IV 域电流曲线（Id-Vg / Id-Vds）。IG 栅流、CV 电容、S、Pulse 不算。"""
    return _domain_of_page(_page_of_curve(name)) == "iv"
