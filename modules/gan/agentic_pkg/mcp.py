# -*- coding: utf-8 -*-
"""MeQLab MCP 客户端（从 agentic_gan.py 拆出，行为不变）。"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time

from agentic_pkg.config import VM_MCP_URL

class McpClient:
    def __init__(self, url: str | None = None):
        self.url = url or VM_MCP_URL
        self._session = None
        self._cm = None
        # 模型参数当前值缓存：evaluate_point 只对变化项发 set_param，
        # 避免每个评估点重设全部参数（约 22 次 × 2–3 s）。
        # 换工程/重载模型时清空（见 call）。
        self._cur: dict = {}

    async def connect(self):
        from mcp import ClientSession
        from mcp.client.sse import sse_client
        self._cm = sse_client(self.url)
        r, w = await self._cm.__aenter__()
        self._session = ClientSession(r, w)
        await self._session.__aenter__()
        await self._session.initialize()

    async def close(self):
        if self._session:
            await self._session.__aexit__(None, None, None)
        if self._cm:
            await self._cm.__aexit__(None, None, None)

    async def call(self, name: str, args: dict | None = None, timeout: float = 600, tries: int = 6):
        """带 BUSY 重试的 MCP 调用。设置 AGENTIC_GAN_VERBOSE=1 可打印每次调用与返回。"""
        verbose = os.environ.get("AGENTIC_GAN_VERBOSE")
        delay = 1.0
        t0 = time.time()
        for attempt in range(tries):
            try:
                res = await asyncio.wait_for(self._session.call_tool(name, args or {}), timeout)
                out = "\n".join(getattr(c, "text", "") for c in res.content)
                if "错误码：9" in out or "BUSY" in out:
                    await asyncio.sleep(delay)
                    delay = min(delay * 1.6, 10.0)
                    continue
                if verbose and not getattr(self, "suppress_log", False):
                    short = {k: v for k, v in (args or {}).items()
                             if k not in ("model_source_name", "device_type", "device_polarity")}
                    print(f"         [MCP] {name} {json.dumps(short, ensure_ascii=False)[:90]}"
                          f" → {time.time()-t0:.1f}s  {out.splitlines()[0][:60] if out else ''}")
                # 参数缓存：set_param 成功即记录；换工程/重载模型时清空。
                if name == "set_param":
                    try:
                        _pn = str((args or {}).get("param_name") or "")
                        _pv = (args or {}).get("param_value")
                        if _pn and _pv is not None:
                            self._cur[_pn] = float(_pv)
                    except (TypeError, ValueError):
                        pass
                elif name in ("load_model", "open_project", "generate_project",
                              "remove_model_source", "add_model_source"):
                    self._cur.clear()
                # r68：完整 MCP 调用记录（不受 VERBOSE 影响；默认写）
                _mcp_log(name, args, out, time.time() - t0, "ok")
                return out
            except asyncio.TimeoutError:
                await asyncio.sleep(delay)
                delay = min(delay * 1.6, 10.0)
        _mcp_log(name, args, "BUSY", time.time() - t0, "busy")
        return "BUSY"

    async def getp(self, ctx, p: str) -> float | None:
        out = await self.call("get_param", {"model_source_name": ctx["model"], "param_name": p})
        m = re.search(r"值：\s*([-+0-9.eE]+)", out)
        return float(m.group(1)) if m else None

    async def setp(self, ctx, p: str, v: Any):
        r = await self.call("set_param", {
            "model_source_name": ctx["model"], "node_name": ctx["node"],
            "param_name": p, "param_value": str(v)})
        _j("set_param", param=p, value=v)
        return r

    async def _view_batch(self, ctx, pages, filter_name, source_name: str | None = None):
        """测一批页（≤4）。source_name 指定数据源；缺省用主源。

        多数据源（2026-11-03）：IV 与 CV 不能放进同一个 pms —— load_data 会
        「成功」但不注册数据源。可行路线是同工程多个数据源，各自 filter，
        每次 view 的 filter_string / source_string 绑定到该源。
        """
        src = source_name or ctx.get("source") or "data"
        sdef = (ctx.get("sources") or {}).get(src) or {}
        fn = filter_name or sdef.get("filter") or f"{src}(Sweep)"
        # pages 为空 = S 参数 MultiplePage 过滤器：它没有"单页名"概念，
        # 挂空页名一次返回全部视图组（2010 实测 4 组），误差取聚合值。
        vfs = {"view_fields": ([{
            "filter_string": f"name,{fn}",
            "source_string": f"{src}, {ctx['model']}",
            "page_string": p, "selection_string": "xr(0,1)"} for p in pages]
            if pages else [{
                "filter_string": f"name,{fn}",
                "source_string": f"{src}, {ctx['model']}",
                "selection_string": "xr(0,1)"}])}
        eg_last = ""
        for _ in range(3):
            await self.call("clear_views")
            r = await self.call("view", vfs)
            if "成功" not in r:
                await asyncio.sleep(1)
                continue
            # 轮询到仿真完成（误差非 nan），而不是固定 sleep 6s：
            # 快时 2-4 秒返回，慢时最多等 30 秒。
            # 超时自适应：以最近一次成功批次耗时为基准 ×3，下限 30 s、上限 120 s。
            # dense 数据（41×16）仿真慢，固定 30 s 会把「还没算完」判成失败。
            _t0 = time.time()
            deadline = _t0 + max(30.0, min(120.0,
                                          3 * getattr(self, "_view_timeout", 10.0)))
            zero_hits = 0
            nan_hits = 0
            while time.time() < deadline:
                await asyncio.sleep(2)
                eg = await self.call("get_view_group_error")
                eg_last = eg
                # NaN 是模型输出坏点，不是「仿真慢」——等满 deadline 没意义。
                # scan 的 mexpaccd=4.335 候选实测：9 源 × 120s×3 ≈ 1–2 小时/组。
                if "nan" in eg:
                    nan_hits += 1
                    if nan_hits >= 2:
                        print(f"         [view] 连续 {nan_hits} 次 nan："
                              f"参数点不可仿真 {pages[:4] or '(空页)'}")
                        return eg_last, False
                    continue
                nan_hits = 0
                # r60：页名/视图组未注册 → 立即失败，不再当成“仿真慢”等 120s。
                if "no view group loaded" in eg:
                    return eg, False
                if "共 0 个视图" in eg:
                    # 「0 视图」有两种原因：页名不匹配（真错），或 view 返回成功
                    # 但仿真尚未完成（dense/大网格常见）。以前立即 break → 整批
                    # 重试，慢仿真被误杀，实测 iv_step12 出现 111 次，而 sample
                    # 只有 0–7 次。连续 3 次（约 6 s）仍为 0 才判定失败。
                    zero_hits += 1
                    if zero_hits >= 3:
                        print(f"         [view] 连续 {zero_hits} 次 0 视图："
                              f"页名未匹配或仿真失败 {pages[:4]}")
                        break
                    continue
                zero_hits = 0
                if "nan" not in eg and "聚合误差" in eg:
                    self._view_timeout = max(2.0, time.time() - _t0)
                    return eg, True
        # 连续失败 → 放宽下次超时（上限 60 s，deadline 封顶 120 s），
        # 避免 dense/大网格从第一次就因 30 s 不够而永远失败。
        self._view_timeout = min(60.0, getattr(self, "_view_timeout", 10.0) * 2)
        return eg_last, False

    async def probe_source_pages(self, ctx, src: str,
                                 filter_name: str | None = None) -> dict:
        """r60：空页 view 探测该源在 MeQLab 里的实际视图组（数据驱动）。

        用空 page_string 让 MeQLab 自报该源的全部视图组；返回：
          {"mode": "empty"|"page", "n": 视图组数, "names": [...], "source": src}
        - n ≤ 4：后续可直接空页 view（一次覆盖全部组），不依赖 pms group 名；
        - n > 4：超出 MCP 单次 4 组上限，后续仍需按页名分批（旧数据路径）。
        不在这里猜测页名格式，页名以 MeQLab 返回的视图组名称为准。
        """
        sdef = (ctx.get("sources") or {}).get(src) or {}
        fn = filter_name or sdef.get("filter") or f"{src}(Sweep)"
        vfs = {"view_fields": [{
            "filter_string": f"name,{fn}",
            "source_string": f"{src}, {ctx['model']}",
            "selection_string": "xr(0,1)"}]}
        for _ in range(3):
            await self.call("clear_views")
            r = await self.call("view", vfs)
            if "成功" not in r:
                await asyncio.sleep(1)
                continue
            deadline = time.time() + 30
            while time.time() < deadline:
                await asyncio.sleep(2)
                eg = await self.call("get_view_group_error")
                if "no view group loaded" in eg:
                    break
                if "共 0 个视图" in eg:
                    continue
                if "聚合误差" in eg:
                    names = re.findall(r"^\s*-\s*\(([^)]+)\)", eg, re.M)
                    n = len(re.findall(r"error=", eg)) or len(names)
                    return {"mode": ("empty" if n <= 4 else "page"),
                            "n": n, "names": names[:8], "source": src}
        return {"mode": "empty", "n": 0, "names": [], "source": src}

    async def probe_page_categories(self, ctx, filter_name: str | None = None) -> set:
        """一次性探测该 filter 里真实存在的页名（category）。

        MeQLab 的 view 对不存在的 page_string 也返回「成功」，只是视图组为 0，
        导致「页名错」和「仿真慢」在 _view_batch 里无法区分（dense 数据实测：
        iv_step12 出现 111 次 0 视图，几乎全是慢仿真被误判）。这里用空 page
        探测一次并把真实页名缓存到 ctx，后续 view_pages 先过滤，
        0 视图就只剩「还没算完」一种含义。
        """
        _src = ctx.get("source") or "data"
        _sdef = (ctx.get("sources") or {}).get(_src) or {}
        # r17/r22：优先用该源自己的 filter；S 源也是 (Sweep)——官方建议调参
        # 用 Ordinary Page，sp(Sweep) 是 Ordinary 且与 QA 报告同口径。
        fn = filter_name or _sdef.get("filter") or ctx.get("filter") or f"{_src}(Sweep)"
        vfs = {"view_fields": [{
            "filter_string": f"name,{fn}",
            "source_string": f"{_src}, {ctx['model']}",
            "selection_string": "xr(0,1)"}]}
        await self.call("clear_views")
        r = await self.call("view", vfs)
        if "成功" not in r:
            return set()
        deadline = time.time() + 30
        while time.time() < deadline:
            await asyncio.sleep(2)
            eg = await self.call("get_view_group_error")
            if "共 0 个视图" in eg:
                continue
            if "nan" not in eg and "聚合误差" in eg:
                return set(re.findall(r"^\s*-\s*\(([^)]+)\)", eg, re.M))
        return set()

    async def view_4pages(self, ctx, filter_name: str | None = None):
        """兜底：没有数据画像时，直接问 MeQLab「这个 filter 有哪些页」。

        不再写死 ["id_vd", "Id_Vg@vds=10", …] —— 换一份 CV / Pulse / S 参数数据
        时，那些名字根本不存在。这里改成先探测，再按探测结果测。
        """
        _src2 = ctx.get("source") or "data"
        _sdef2 = (ctx.get("sources") or {}).get(_src2) or {}
        # r17/r22：S 源同样用 (Sweep)（Ordinary Page），不再用 MultiplePage 的 Spec_Freq
        fn = filter_name or _sdef2.get("filter") or ctx.get("filter") or f"{_src2}(Sweep)"
        # 探测：挂一个空页名，MeQLab 会返回该 filter 的全部视图
        vfs = {"view_fields": [{"filter_string": f"name,{fn}",
                                "source_string": f"{_src2}, {ctx['model']}",
                                "selection_string": "xr(0,1)"}]}
        await self.call("clear_views")
        await self.call("view", vfs)
        # 与 _view_batch 一致：轮询到仿真真正完成，而不是固定 sleep(6)。
        # 固定等 6 s：快时白等，慢时拿到残缺/nan —— 和 10-31 前的主路径同一个坑。
        eg = ""
        deadline = time.time() + 30
        while time.time() < deadline:
            await asyncio.sleep(2)
            eg = await self.call("get_view_group_error")
            if "共 0 个视图" in eg:
                continue            # 仿真未完成，继续等（这里没有页名可比）
            if "nan" not in eg and "聚合误差" in eg:
                break
        _, per = parse_error(eg)
        vals = list(per.values())
        agg = sum(vals) / len(vals) if vals else None
        return agg, per

    async def view_pages(self, ctx, profile=None, filter_name: str | None = None,
                         domains=None):
        """按数据画像决定测哪些页，每批 ≤4（MCP 一次最多 4 个视图）。

        domains: 可选域集合（{"iv","cv","s","pulse"}）。给定时只测这些域的页——
        用于初模/域内阶段（提初模只需单域特性，docs/domain-extraction-flow-2026-11-05.md）；
        None = 全域（联调/refine/候选阶段）。
        没有画像（或画像里没有页）时回退到 view_4pages 的固定清单。
        """
        # 优先用 page（MeQLab 的真实页名），其次 id。
        # 带 source 的页来自额外数据源（如 CV），分批时按源拆分。
        entries = [{"name": p.get("page") or p.get("id"),
                    "source": p.get("source")}
                   for p in (profile or {}).get("pages") or []
                   if (p.get("page") or p.get("id"))]
        # r40：Cds 页在部分合成数据里 category 写错（cds_vds，MeQLab 不认）或
        # 页名不匹配，view 会连续 3 次 0 视图重试（30–120s/批），把 CV 域评估
        # 拖到 2–3 分钟/点。官方 DC 细项不含 Cds（rms_errors_by_page 也排除），
        # 直接跳过，避免拖慢整个搜索。
        entries = [e for e in entries
                   if not str(e.get("name") or "").lower().startswith("cds")]
        # 域过滤：只保留本域页（若画像里没有该域页则不过滤，避免空评估）
        if domains:
            _dom_keep = [e for e in entries if _domain_of_page(e["name"]) in domains]
            if _dom_keep:
                entries = _dom_keep
        # 去重（同名同源）：CV 的多个 vds 页共用同一个 page_string 时只测一次
        dedup, seen = [], set()
        for e in entries:
            key = (e["source"], e["name"])
            if key in seen:
                continue
            seen.add(key)
            dedup.append(e)
        entries = dedup
        if not entries:
            return await self.view_4pages(ctx, filter_name)
        # 页名预检只针对主源（cats 是主源 filter 探测出来的）；额外源刚按本次
        # 数据文件加载，页名来自同一份画像，不需要也不应拿主源的页集合去过滤。
        cats = ctx.get("page_categories")
        main_src = ctx.get("source") or "data"
        if cats:
            # category 与 profile 页名口径不同：
            #   cats  = 括号里的 category（如 Id_Vg）
            #   ids   = 页名 + 偏置（如 Id_Vg@vds=10）
            # 精确相等只能匹配到 id_vd，会把所有 Id_Vg@vds=* 误判为不存在
            # （实测 iv_step12_cont：四个转移特性页全被跳过，GUI 只剩输出特性）。
            def _cat_ok(p):
                s = str(p)
                return s in cats or s.split("@")[0] in cats
            keep = [e for e in entries
                    if (e["source"] or main_src) != main_src or _cat_ok(e["name"])]
            if keep:
                _keep_ids = {id(e) for e in keep}
                drop = [e["name"] for e in entries if id(e) not in _keep_ids]
                if drop:
                    print(f"         ⚠️ profile 页名在数据源里不存在，跳过：{drop}")
                entries = keep
            # keep 为空 → 命名口径不同，不过滤，仍走原路径
        groups: dict[str, list] = {}
        for e in entries:
            groups.setdefault(e["source"] or main_src, []).append(e["name"])
        all_per = {}
        missing = set()
        # S 参数源（r17/r22）：用 Ordinary Page 的 sp(Sweep)，页名不是 pms group 名；
        # 挂空页名一次测视图组，用聚合误差作为该源误差。
        _src_dom = ctx.get("source_domains") or {}
        for src, names in groups.items():
            if _src_dom.get(src) == "s":
                _specs = (ctx.get("sp_pages") or {}).get(src) or []
                if _specs:
                    # 按 page_string 分批（每批 ≤4，MCP 上限），覆盖全部偏置
                    for _i in range(0, len(_specs), 4):
                        _batch = _specs[_i:_i + 4]
                        eg, ok = await self._view_batch(
                            ctx, [b["page"] for b in _batch], None, src)
                        # 按视图返回顺序取误差：get_view_group_error 的视图名里
                        # 括号内页名相同、vds 相同，用字典键会互相覆盖（vgs 不同）。
                        _vals = [float(x) for x in
                                 re.findall(r"error=([-+0-9.eE]+)", eg or "")]
                        _vals = [v for v in _vals if v == v]   # 去掉 nan
                        for _j, _b in enumerate(_batch):
                            if _j < len(_vals):
                                all_per[f"{src}:sp@vgs={_b['vgs']};vds={_b['vds']}"] = _vals[_j]
                        if not ok:
                            missing.update(b["page"] for b in _batch)
                    print(f"         [view] S 源 {src}：{len(_specs)} 页，"
                          f"{len(_specs)//4 + (1 if len(_specs) % 4 else 0)} 批")
                else:
                    # 回退：空页（只覆盖前 4 组）
                    eg, ok = await self._view_batch(ctx, [], None, src)
                    agg_s, per_s = parse_error(eg)
                    if ok and isinstance(agg_s, (int, float)):
                        all_per[f"{src}:sp(Sweep)"] = agg_s
                    else:
                        missing.update(names)
                continue
            # Pulse 源（r39）：视图误差为 NA，必须导出 .printtr0 后自算
            if _src_dom.get(src) == "pulse":
                _pinfo = (ctx.get("pulse_sources") or {}).get(src) or {}
                _pth = str(_pinfo.get("path") or "")
                if _pinfo.get("mediate"):
                    _perr = _pulse_errors(ctx, src, _pth)
                    if _perr:
                        all_per.update(_perr["per"])
                    else:
                        missing.update(names)
                        print(f"         ⚠️ pulse 源 {src}：printtr0 未找到或解析失败")
                else:
                    missing.update(names)
                    print(f"         ⚠️ pulse 源 {src}：未配置 mediate，跳过")
                continue
            # 单一主源时保持调用方传入的 filter_name（历史行为）；
            # 额外源一律用它自己的 filter（ctx.sources[src]["filter"]）。
            fn = (filter_name if src == main_src else None)
            # r60：视图侧数据驱动——探测到该源视图组 ≤4 时直接空页 view，
            # 不再把 pms group 名当 page_string（Primarius 名与 MeQLab 口径不同）。
            _mode = ((ctx.get("source_pages") or {}).get(src) or {}).get("mode")
            if _mode == "empty":
                eg, ok = await self._view_batch(ctx, [], fn, src)
                _, per = parse_error(eg)
                all_per.update(per)
                if not ok:
                    missing.update(names)
                continue
            for i in range(0, len(names), 4):
                batch = names[i:i + 4]
                eg, ok = await self._view_batch(ctx, batch, fn, src)
                if not ok:
                    # r59：Primarius 原始页名（如 MOS_Id_Vds_Vgs）作为
                    # page_string 时 MeQLab 可能返回成功但不加载视图组
                    # （no view group loaded）。回退到空页 view：每个源
                    # 一次返回全部视图组（MCP 上限 4 组），用聚合/逐组误差。
                    eg2, ok2 = await self._view_batch(ctx, [], fn, src)
                    if ok2 and eg2:
                        print(f"         [view] {src}：指定页名未加载 → 回退空页")
                        eg, ok = eg2, True
                _, per = parse_error(eg)
                all_per.update(per)
                if not ok:
                    missing.update(batch)
        if missing:
            print(f"         ⚠️ 视图缺失 {len(missing)}/{len(entries)} 页："
                  f"{sorted(missing)} → 本轮误差只覆盖其余页（会被低估）")
        vals = list(all_per.values())
        agg = sum(vals) / len(vals) if vals else None
        return agg, all_per
