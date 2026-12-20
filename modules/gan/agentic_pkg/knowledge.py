# -*- coding: utf-8 -*-
"""参数知识库与域映射（从 agentic_gan.py 拆出，行为不变）。"""
from __future__ import annotations

import json
import os
import pathlib

_KB_PARAMS = None

# 语言开关（与提示词共用）：zh 用 desc_zh（缺省回退英文 desc），en 用 desc。
_LANG = os.environ.get("AGENTIC_GAN_PROMPT_LANG", "zh").strip().lower()


def desc_of(p: dict) -> str | None:
    """按当前语言取参数描述（双语知识库投影）。"""
    zh, en = p.get("desc_zh"), p.get("desc")
    return (zh or en) if _LANG == "zh" else (en or zh)


def kb_params() -> dict:
    """知识库里的参数元信息（name → {group, desc, unit, ...}）。"""
    global _KB_PARAMS
    if _KB_PARAMS is not None:
        return _KB_PARAMS
    path = (pathlib.Path(__file__).resolve().parent.parent
            / "knowledge" / "params" / "all.json")
    try:
        _KB_PARAMS = json.loads(path.read_text(encoding="utf-8")).get("params") or {}
    except Exception:
        _KB_PARAMS = {}
    return _KB_PARAMS

def param_catalog_for_llm(ctx: dict | None = None) -> dict:
    """plan 参数目录：按数据域/开关/固定参数过滤（ctx=None 时返回全量）。

    全量 199 项会把 prompt 撑到十几万字符（Qwen 长尾/超时）；过滤后保留
    「有数据来源」或核心组/常用电容/access/trap 参数，约 50–70 项。
    """
    kb = kb_params()
    if not ctx:
        names = list(kb)
    else:
        keep_groups = {"core_channel", "self_heating", "gate_leakage", "basic_temp"}
        keep_extra = {
            "cgso", "cgdo", "cdso", "cgdl", "vdsatcv", "cj0", "aj", "dj",
            "vbi", "adosi", "bdosi", "cfg", "cfgd",
            "rsc", "rdc", "ns0accs", "ns0accd", "u0accs", "u0accd",
            "mexpaccs", "mexpaccd",
            "rtrap1", "rtrap2", "ctrap1", "ctrap2", "vofftr", "eta0tr",
        }
        fixed = set((ctx.get("fixed_params") or {}))
        names = []
        for n, p in kb.items():
            if p.get("is_switch") or n in fixed:
                continue
            g = p.get("group")
            if g in ("field_plate", "noise", "instance"):
                continue
            ext = p.get("extraction") or {}
            if not (g in keep_groups or n in keep_extra or ext.get("data")):
                continue
            names.append(n)
    out = {}
    for name in names:
        p = kb[name]
        ext = p.get("extraction") or {}
        item = {
            "desc": desc_of(p), "unit": p.get("unit"),
            "default": p.get("default"), "lo": p.get("lo"), "hi": p.get("hi"),
            "group": p.get("group"), "ref": str(ext.get("ref_value") or "")[:40],
        }
        if ext.get("data"):
            item["data"] = str(ext["data"])[:100]
        if ext.get("method"):
            item["method"] = str(ext["method"])[:20]
        if p.get("is_switch"):
            item["is_switch"] = True
        out[name] = item
    return out

def _load_combo_doc() -> dict:
    path = (pathlib.Path(__file__).resolve().parent.parent
            / "knowledge" / "params" / "combos.json")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}

def load_combos() -> list:
    """已知的物理耦合组合（候选，不是强制）。"""
    global _COMBOS_CACHE
    if _COMBOS_CACHE is None:
        _COMBOS_CACHE = [c for c in (_load_combo_doc().get("combos") or [])
                         if isinstance(c, dict)]
    return _COMBOS_CACHE

_COMBOS_CACHE = None

def _coupling_hint_text() -> str:
    """把 combos.json 压缩成 plan 提示词里的耦合组清单。

    单一真相源：改 combos.json 自动更新提示词，避免“知识库与提示词两份”。
    '+'/'-' 表示建议移动方向（缺省同向）。
    """
    lines = []
    for c in load_combos():
        ps = [str(p) for p in (c.get("params") or [])]
        if len(ps) < 2:
            continue
        d = c.get("direction") or {}
        dtxt = " ".join(
            f"{p}{'+' if int(d.get(p, 1)) > 0 else '-'}" for p in ps)
        note = str(c.get("reason") or "")[:60]
        lines.append(f"  - {dtxt}  (priority {c.get('priority', 99)}; {note})")
    return "\n".join(lines) or "  - (none)"

def _families_from_facts(facts: dict) -> list:
    """从数据事实推断数据域（families），供 reference_order 选官方顺序。

    不再默认 dc_iv（那是写死 IV 的残留）。按 groups 的 kind 集合推断，
    联调时多个域都返回（如 IV+CV 联调 → ["dc_iv", "cv"]）。
    kind 由 _classify_group 给出，本身是结构驱动的（按轴/扫描变量，不按组名）。
    """
    kinds = {g.get("kind") for g in (facts or {}).get("groups") or []}
    families = []
    if kinds & {"iv_output", "iv_transfer"}:
        families.append("dc_iv")
    # IG 页（Ig-Vg）在 _classify_group 里会落成 iv_transfer，靠组名补识别，
    # 否则 combos.json 的 family="ig" 组合会被过滤掉。
    if any(str(g.get("name") or "").lower().startswith(("ig_", "igvd", "igvg"))
           or "ig_vg" in str(g.get("name") or "").lower()
           or "ig_vd" in str(g.get("name") or "").lower()
           for g in (facts or {}).get("groups") or []):
        families.append("ig")
    if "cv" in kinds:
        families.append("cv")
    if kinds & {"pulse_iv", "pulse"}:
        families.append("pulse")
    # rf 暂无对应 order_hint；S 参数数据时这里返回空，reference_order 会兜底。
    return families or ["dc_iv"]

def reference_order(facts: dict | None = None) -> str:
    """官方推荐顺序，给 plan 做参考。按数据事实推断数据域，联调时多域并列。"""
    hints = _load_combo_doc().get("order_hints") or {}
    families = _families_from_facts(facts)
    keys = [f for f in families if f in hints]
    if not keys:
        keys = ["dc_iv"] if "dc_iv" in hints else []
    parts = []
    for k in keys:
        seq = hints.get(k) or []
        if seq:
            parts.append(f"{k}: " + " → ".join(str(x) for x in seq))
    return "；".join(parts) or "（无参考顺序）"

def _domain_of_stage(stage_name: str, params=None) -> str:
    """阶段域：显式标注（r33 的 "s:rsc+rdc"）> 参数归属 > 阶段名关键字。"""
    n = str(stage_name or "").lower()
    if ":" in n:
        pref = n.split(":", 1)[0].strip()
        ds = [d for d in pref.split("+")
              if d in ("iv", "ig", "cv", "s", "pulse")]
        if ds:
            return ds[0]
    if params:
        d = _domain_of_params(params)
        if d:
            return d
    for d, kws in (("cv", ("cg", "cv", "caps")), ("pulse", ("trap", "pulse")),
                   ("s", ("s_", "sp", "rf", "parasit"))):
        if any(k in n for k in kws):
            return d
    return "iv"


DOMAIN_PARAMS = {
    "iv": {
        "voff", "nfactor", "eta0", "vdscale", "u0", "ua", "vsat", "rsc", "rdc",
        "rth0", "ute", "thesat", "lambda", "cdscd", "delta", "at", "kt1",
        "kns0", "ns0accs", "ns0accd", "k0accs", "k0accd", "u0accs", "u0accd",
        "mexpaccs", "mexpaccd", "vsataccs", "lsg", "ldg", "rdlag", "cdlag",
        "imen", "imin", "shmod",
    },
    # r83：栅漏电（IG）独立成域——参数只进栅二极管方程，与 Ids 参数正交；
    # 单独成域后误差口径/预算/页级门可以独立，不再与 Id 两页混在一起互相稀释。
    "ig": {
        "gatemod", "igsdio", "igddio", "njgs", "njgd", "ktgs", "ktgd",
    },
    "cv": {
        "cgso", "cgdo", "cgdl", "vdsatcv", "adosi", "bdosi", "cfg", "cfgd",
        "cdso", "cbdo", "cbso", "cbgo", "cj0", "aj", "dj", "vbi", "mz",
        "cfgdsm", "cfgd0", "qm0i", "gamma0i", "gamma1i", "ktvbi", "ktcfg",
        "ktcfgd",
    },
    "s": {
        "lg", "ld", "ls", "rg", "rds", "rsub", "rsub1", "rsub2", "rsub3",
        "rshg", "xgw", "lgate", "ldrain", "lsource", "rg_ext",
    },
    "pulse": {
        "trapmod", "rtrap1", "rtrap2", "rtrap3", "ctrap1", "ctrap2", "ctrap3",
        "atrapvoff", "btrapvoff", "atrapeta0", "btrapeta0", "atraprs", "btraprs",
        "atraprd", "btraprd", "a1", "vofftr", "cdscdtr", "eta0tr", "rontr1",
        "rontr2", "rontr3", "vatrap", "talpha", "vtb", "deltax",
    },
}

def _domain_of_params(params) -> str:
    """按参数归属的多数决定域；混合/未知默认 iv。"""
    counts: dict[str, int] = {}
    for p in params or []:
        for d, pset in DOMAIN_PARAMS.items():
            if p in pset:
                counts[d] = counts.get(d, 0) + 1
                break
    if not counts:
        return "iv"
    return max(counts, key=counts.get)
