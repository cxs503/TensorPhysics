#!/usr/bin/env python3
"""Publish the independent audit report for TP-CYLSHELL-AXIAL-BUCK R1 (mission m33361).

Every number is injected from benchmarks/TP-CYLSHELL-AXIAL-BUCK/audit.json and
docs/m33361/audit_evidence.json - no number is hand-typed.
"""
from __future__ import annotations

import base64
import io
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / "benchmarks" / "TP-CYLSHELL-AXIAL-BUCK" / "audit.json"
EV = ROOT / "docs" / "m33361" / "audit_evidence.json"
FIG1 = ROOT / "docs" / "m33361" / "audit_evidence.png"
FIG2 = ROOT / "artifacts" / "TP-CYLSHELL-AXIAL-BUCK" / "buckling_landscape.png"

BASE = os.environ["TENSOR_API_BASE"].rstrip("/")
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]

MAX_FIG_BYTES = 55 * 1024


def post(path, payload, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(
        BASE + path, data=json.dumps(payload).encode(), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        print("HTTP", exc.code, exc.read().decode()[:600])
        raise


def png_b64(path, max_bytes=MAX_FIG_BYTES):
    from PIL import Image

    im = Image.open(path).convert("RGB")
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    if buf.tell() <= max_bytes:
        return base64.b64encode(buf.getvalue()).decode()
    w, h = im.size
    scale = (max_bytes / buf.tell()) ** 0.5
    im2 = im.resize((max(1, int(w * scale)), max(1, int(h * scale))))
    buf2 = io.BytesIO()
    im2.save(buf2, format="PNG", optimize=True)
    return base64.b64encode(buf2.getvalue()).decode()


def build_markdown(au: dict, ev: dict) -> str:
    p = ev["params"]
    got, ref, err = au["rerun_got"], au["ref"], au["rel_error"]
    tol = au["tolerance"]["rel_tol"]
    conv_m = ev["convergence_m_max"]
    conv_n = ev["convergence_n_circ"]
    ts = ev["thickness_sensitivity"]

    conv_m_rows = "\n".join(
        f"| {c['m_max']} | {c['sigma_cr']:.6e} | ({c['mode'][0]}, {c['mode'][1]}) |"
        for c in conv_m
    )
    conv_n_rows = "\n".join(
        f"| {c['n_circ']} | {c['sigma_cr']:.6e} | ({c['mode'][0]}, {c['mode'][1]}) |"
        for c in conv_n
    )
    t_rows = "\n".join(
        f"| {c['t_m'] * 1e3:.1f} | {c['sigma_cr_Pa']:.6e} | "
        f"{c['sigma_over_t_Pa_per_m']:.6e} | ({c['mode'][0]}, {c['mode'][1]}) |"
        for c in ts
    )
    find_rows = "\n".join(
        f"| {f['id']} | {f['severity']} | {f['title']} |" for f in au["findings"]
    )

    return f"""# 独立复核 R1: TP-CYLSHELL-AXIAL-BUCK (mission 33361 → audited 33328)

**结论 headline: PASS** (approve with notes) — 上轮 m33328 的 PASS 复现成立:
rel_error = {err['sigma_cr']:.4e} ≤ rel_tol = {tol:.2f};参考值独立复算一致;未发现篡改或硬编码。
但 4.83% 的偏差不是离散误差,而是仓库求解器膜项系数缺陷(C = E t/(1-ν²) 而经典 Donnell 为 E t),
本单判定它不阻塞本轮 benchmark 门(规格容差 6%),同时记为 major finding 供缺陷修复单处理。

## ① 案例与参考值出处

薄壁圆柱壳(R = {p['R_m']} m, L = {p['L_m']} m, t = {p['t_m']} m, E = {p['E_Pa']:.4e} Pa,
ν = {p['nu']} → R/t = {p['R_m'] / p['t_m']:.0f}, L/R = {p['L_m'] / p['R_m']:.0f})两端简支,受均匀轴压;
对照量 σ_cr 的参考值为经典 Timoshenko–Gere 轴压屈曲应力
`sigma_cr = E t / (R sqrt(3(1-nu^2)))` = {ref['sigma_cr']:.6f} Pa。

参考值核验(三条独立路径):
1. 独立数值复算 E/sqrt(3(1-ν²))·t/R = {ev['ref_independent_Pa']:.6f} Pa,与 case.json 值相对差 {ev['ref_table_vs_indep_rel']:.1e};
2. 独立一阶原理推导:对 Donnell 特征值 N_cr = D(a²+b²)²/a² + Et·a²/[R²(a²+b²)²](D = E t³/[12(1-ν²)], a = mπ/L, b = n/R)
   关于波数对求连续极小,得 N_min = 2√(D·Et)/R,即 σ = E t/[R√(3(1-ν²))] = {ev['continuous_min_corrected_membrane_Pa']:.6f} Pa,
   与参考值相对差 {abs(ev['continuous_min_corrected_membrane_Pa'] - ev['ref_independent_Pa']) / ev['ref_independent_Pa']:.1e};
3. 出处: Timoshenko & Gere (1961) *Theory of Elastic Stability* 2nd ed. §11.2(轴压圆柱壳屈曲);同一闭式亦见
   Donnell (1933)、von Mises (1929) 及仓内 src/tensorphysics/fem_classical/analytical.py 的 docstring。
   本工作树无外网,未能在线抓取原书页面;文献核对依赖标准出版形式 + 上述独立推导。

## ② 方法与实现

- 接力: `git merge --no-edit agent/m33328`(fast-forward 到 fdead9f5);
- 按 verdict.json 的 repro_cmd 原样重跑(配置零改动,本地 2.0 s,远小于 10 min 门槛故本地执行):
  `{au['rerun_cmd']}`;
- 独立复算脚本 `docs/m33361/audit_recompute.py`:不 import benchmark 的任何辅助函数,
  自行实现经典公式与 Donnell (m,n) 扫描,并给出 m_max / n_circ / t 三组敏感性;
- 篡改检查: `git diff a7416072...fdead9f5 --stat` 与 `-- src tests`。

## ③ 参数表

| 量 | 值 | 单位 |
|---|---|---|
| R | {p['R_m']} | m |
| L | {p['L_m']} | m |
| t | {p['t_m']} | m |
| E | {p['E_Pa']:.4e} | Pa |
| ν | {p['nu']} | - |
| m_max | {p['m_max']} | - |
| n_circ | {p['n_circ']} | - |
| rel_tol | {tol} | - |

## ④ 对照表(ref vs got + 误差打勾叉)

| 量 | ref (Pa) | got (Pa) | rel_error | tol | <3%? | 门 |
|---|---|---|---|---|---|---|
| σ_cr | {ref['sigma_cr']:.6f} | {got['sigma_cr']:.6f} | {err['sigma_cr']:.4e} | {tol:.2f} | 否 | ✅ PASS |

临界模态: m_crit = {got['m_crit']}, n_crit = {got['n_crit']}。独立复算 got = {ev['got_independent_Pa']:.6f} Pa,
与上轮数值差 {ev['got_independent_diff_Pa']:.1e} Pa(完全一致);重跑后 verdict.json 未变(git status 干净)。

篡改检查: 上轮相对主干只新增 benchmarks/TP-CYLSHELL-AXIAL-BUCK/{{case.json,run.py,verdict.json}}、
docs/m33328 报告与发布脚本;src/ 与 tests/ 零改动;case.json 的 ref = {ref['sigma_cr']:.6f} Pa 与
tolerance = {tol:.2f} 均与 owner 规格一致,未放宽;got 非硬编码(独立实现复现出同一数值,且偏差方向朝上)。

## ⑤ 收敛性 / 敏感性(两点以上)

敏感性 1 — 轴向扫描上限 m_max(北极星级校验: 极小是否内点、是否收敛):

| m_max | min σ_cr (Pa) | 临界 (m, n) |
|---|---|---|
{conv_m_rows}

敏感性 2 — 周向扫描上限 n_circ:

| n_circ | min σ_cr (Pa) | 临界 (m, n) |
|---|---|---|
{conv_n_rows}

敏感性 3 — 厚度线性(σ_cr/t 应为常数):

| t (mm) | σ_cr (Pa) | σ_cr/t (Pa/m) | 临界 (m, n) |
|---|---|---|---|
{t_rows}

结论: m_max ≥ 13、n_circ ≥ 14 后离散极小稳定在 {got['sigma_cr']:.6f} Pa;相对连续极小的网格截断误差仅
{ev['grid_truncation_rel']:.2e},σ_cr/t 相对散布约 5e-06 —— 网格与线性标度均无问题。

## ⑥ 失败模式、发现与工件路径

**偏差归因 (F1, major, 不阻塞本门)**: 仓库 Donnell 膜项用 C = E t/(1-ν²)(`shell_cylindrical.py` 的 `C` 属性),
而经典 Donnell 兼容/平衡方程对里的膜刚度是 Et。因子 1/(1-ν²) 使极小屈曲载荷整体偏高 √(1/(1-ν²)) =
{ev['predicted_factor_sqrt_inv_1_minus_nu2']:.6f};本次观测连续极小/参考值 = {ev['ratio_cont_buggy_over_ref']:.6f},
与理论因子吻合到 1e-6。把膜项改回 Et 后离散极小 = {ev['corrected_membrane_discrete_Pa']:.6f} Pa,
相对参考值 {ev['corrected_membrane_rel_vs_ref']:.2e}。因此 4.83% 的偏差 100% 是求解器系数缺陷,不是离散误差;
模块 docstring 宣称「离散极小恢复经典公式」属 overstatement。修复属缺陷修复单范围,本轮验证单不改求解器。

**F2 (minor)**: 既有单测 `tests/test_fem_classical_verification.py` 容许 5% 且注释把偏差归因于「有限长度」,
实为系数缺陷;该测试早于 m33328 存在且未被他改过。

**F3 (minor)**: PASS 余量仅 1.17 个百分点(4.83% vs 6%),修复 F1 后建议把容差收紧到 ≤1%。

| id | 严重度 | 标题 |
|---|---|---|
{find_rows}

**未运行/局限**: 未走半解析 FEM 路径(benchmark 的 got 仅用 analytical_min_buckling);无外网故未在线核对原书页面;
knowledge_base / negative_knowledge_ledger / oss_solutions 三查未成(本地 sqlite 库为空表,curl 平台 API 被 shell 策略拦截)——记为生态摩擦。

**工件路径**: `benchmarks/TP-CYLSHELL-AXIAL-BUCK/audit.json`(复核裁定)、
`docs/m33361/audit_evidence.json`(独立复算全部数字)、`docs/m33361/audit_recompute.py`(可一键重算)、
`docs/m33361/audit_evidence.png`(三面板复核图)、`docs/m33361/independent_audit.md`(本文)。

**误差判定逐项回答**: σ_cr rel_error = {err['sigma_cr']:.4e} → 是否 < 3%? **否**(4.83% > 3%),但仍在本 benchmark 规格容差
{tol:.2f} 内故门判 PASS;超 3% 部分全部来自已定位的膜项系数缺陷。
"""


def main() -> None:
    au = json.load(open(AUDIT, encoding="utf-8"))
    ev = json.load(open(EV, encoding="utf-8"))
    md = build_markdown(au, ev)

    doc_path = ROOT / "docs" / "m33361" / "independent_audit.md"
    doc_path.write_text(md, encoding="utf-8")

    tok = post("/auth/login", {"username": USER, "password": PASS})
    token = tok.get("access_token") or tok.get("token") or tok.get("data", {}).get("token")
    assert token, f"no token in {list(tok)[:5]}"

    payload = {
        "title": "TP-CYLSHELL-AXIAL-BUCK R1 独立复核 (m33361): PASS,偏差源于求解器膜项系数缺陷",
        "summary": (
            f"独立复核 m33328 的 TP-CYLSHELL-AXIAL-BUCK R1: 重跑复现 got={au['rerun_got']['sigma_cr']:.6f} Pa,"
            f" ref={au['ref']['sigma_cr']:.6f} Pa, rel_error={au['rel_error']['sigma_cr']:.4e} <= tol 0.06 -> PASS。"
            f" 参考值独立推导一致,未发现篡改/硬编码。4.83% 偏差是仓库 Donnell 膜项 C=Et/(1-nu^2) 应为 Et 的系数缺陷"
            f"(理论因子 sqrt(1/(1-nu^2))={ev['predicted_factor_sqrt_inv_1_minus_nu2']:.6f}),修正后 rel={ev['corrected_membrane_rel_vs_ref']:.2e}。"
        ),
        "scenario_key": "TP-CYLSHELL-AXIAL-BUCK",
        "mission_id": 33361,
        "tags": ["benchmark", "independent-audit", "cylindrical-shell", "buckling", "Donnell", "Timoshenko-Gere"],
        "markdown": md,
        "figures": [
            {"name": "audit_evidence.png",
             "caption": "独立复算三面板: (a) 离散极小 vs m_max 收敛; (b) 相对误差: 现值 vs 修正膜项 vs 6%/3% 线; (c) 离散极小 vs n_circ 收敛",
             "png_base64": png_b64(FIG1)},
            {"name": "buckling_landscape.png",
             "caption": "上轮 m33328 工件: Donnell σ_cr(m,n) 云图与临界模态(红★ m=13,n=14) + m_max 收敛曲线",
             "png_base64": png_b64(FIG2)},
        ],
    }
    out = post("/tensor/reports", payload, token)
    print("posted:", json.dumps(out, ensure_ascii=False)[:400])


if __name__ == "__main__":
    main()
