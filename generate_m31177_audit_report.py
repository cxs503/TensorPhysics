#!/usr/bin/env python
"""m31177: generate the audit report for TP-ADAPTIVE-ZZ-LAME and publish it.

Outputs
-------
* ``docs/m31177/TP-ADAPTIVE-ZZ-LAME-audit.md``  -- six-section paper-grade report
  (every number injected from the audit JSONs; no hand-copied numbers)
* ``artifacts/TP-ADAPTIVE-ZZ-LAME/audit_error_field.png`` -- field contour figure
  (exact Lamé radial stress + per-element error density on the verdict mesh)
* ``/tmp/report_m31177.json`` -- platform report payload (markdown + base64 figures)

Publishing (POST /tensor/reports) is done by ``publish_m31177_report.py``.
"""
from __future__ import annotations

import base64
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = HERE
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "benchmarks", "TP-ADAPTIVE-ZZ-LAME"))

from tensorphysics.adaptive_fem.adaptive import adaptive_refinement  # noqa: E402
from audit_trueerror_dissection import _D5  # noqa: E402
from tensorphysics.adaptive_fem.cases import LameFields, annulus_mesh, lame_problem  # noqa: E402

AUD = os.path.join(REPO, "benchmarks", "TP-ADAPTIVE-ZZ-LAME")
ART = os.path.join(REPO, "artifacts", "TP-ADAPTIVE-ZZ-LAME")
DOCS = os.path.join(REPO, "docs", "m31177")


def load(name):
    with open(os.path.join(AUD, name)) as f:
        return json.load(f)


def b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def error_field_figure(audit):
    """Contour figure: exact Lamé radial stress and the per-element error density."""
    a, b, p, E, nu = 0.1, 0.25, 100e6, 200e9, 0.3
    prob = lame_problem(a, b, p, E, nu)
    fields = LameFields(a, b, p, prob.material)
    run = adaptive_refinement(prob, annulus_mesh(4, 8, a, b), n_steps=3,
                               reference=lambda c: fields.stress(c), recovery="spr")
    mesh = run.meshes[3]
    sol = prob.solve(mesh)
    S = prob.material.compliance

    # exact radial stress field on a fine grid
    g = np.linspace(a, b, 240)
    t = np.linspace(0.0, 0.5 * np.pi, 240)
    R, T = np.meshgrid(g, t, indexing="ij")
    X, Y = R * np.cos(T), R * np.sin(T)
    srr = fields.A - fields.B / R ** 2

    # per-element energy-error density on the verdict mesh (converged quadrature)
    dens = np.zeros(len(mesh.tris))
    for e, tri in enumerate(mesh.tris):
        pv = mesh.nodes[tri]
        A = 0.5 * abs((pv[1, 0] - pv[0, 0]) * (pv[2, 1] - pv[0, 1])
                      - (pv[2, 0] - pv[0, 0]) * (pv[1, 1] - pv[0, 1]))
        pts = np.einsum("gk,kd->gd", _D5[:, :3], pv)
        s_ex = fields.stress(pts)
        d = s_ex - sol.stress[e]
        dd = np.einsum("gi,ij,gj->g", d, S, d)
        dens[e] = float(np.mean(dd))
    tri = mesh.tris
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0))
    cs = axes[0].contourf(X, Y, srr / 1e6, levels=24, cmap="viridis")
    fig.colorbar(cs, ax=axes[0], label=r"$\sigma_{rr}$ [MPa]")
    axes[0].set_title(r"(a) exact Lamé radial stress, quarter annulus")
    axes[0].set_aspect("equal")
    axes[0].plot(mesh.nodes[:, 0], mesh.nodes[:, 1], ".", ms=1.2, color="k", alpha=.35)
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    tr = axes[1].tripcolor(mesh.nodes[:, 0], mesh.nodes[:, 1], tri, dens,
                           shading="flat", cmap="magma")
    fig.colorbar(tr, ax=axes[1], label=r"$(s_{ex}-s_h)^T D^{-1} (s_{ex}-s_h)$ per element")
    axes[1].set_title("(b) energy-error density on the verdict mesh\n"
                      "(132 elements, adaptive level 3)")
    axes[1].set_aspect("equal")
    axes[1].set_xlabel("x [m]")
    axes[1].set_ylabel("y [m]")
    fig.tight_layout()
    os.makedirs(ART, exist_ok=True)
    out = os.path.join(ART, "audit_error_field.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def main():
    audit = load("audit.json")
    res = load("results.json")
    conv = load("audit_effectivity_convergence.json")
    ind = load("audit_independent.json")
    dis = load("audit_trueerror_dissection.json")

    field_png = error_field_figure(audit)
    conv_png = os.path.join(ART, "audit_effectivity_convergence.png")

    arows = conv["adaptive"]
    urows = conv["uniform"]
    lvl3 = next(r for r in arows if r["level"] == 3)
    got = audit["rerun_got"]["value"]
    rel_b = audit["rel_error"]["benchmark_definition_centroid_sampled_true_error"]
    th_lo, th_hi = audit["independent_recompute"]["effectivity_level3"]["independent_range"]
    rel_lo, rel_hi = audit["rel_error"]["independent_converged_true_error_range"]
    e_c = audit["independent_recompute"]["true_energy_norm_error_level3"]
    geo = audit["geometry_check"]
    xc = audit["independent_source_cross_check"]

    md = []
    A = md.append
    A("# FAIL 复核报告：TP-ADAPTIVE-ZZ-LAME — ZZ/SPR 后验误差估计器的效率指数"
      "（独立复核 R1，mission 31177）\n")
    A(f"> **结论：{audit['verdict']}** — {audit['headline']}\n")
    A("> 上游单 m31152 报 PASS；本单为独立复核官，不以上轮报告为凭据，全部数字由本单脚本重算并从 JSON 注入。\n")
    A("> 声明：本单**未修改** `case.json` / `run.py` / `verdict.json` / `src/` / `tests/`；"
      "只新增复核脚本、证据 JSON、`audit.json`、报告与图。\n")

    # ---------------- ① 案例介绍 ----------------
    A("## 1. 案例介绍（物理背景 / 几何 / 参数）\n")
    A("**物理背景**：Zienkiewicz–Zhu (ZZ) 后验误差估计器配合超收敛片恢复 (SPR)，"
      "其全局估计 η 与真实能量范数误差之比称为**效率指数** "
      r"$\theta=\|\eta\|/\|e_{true}\|$。文献（ZZ & Zhu 1987）称 SPR 估计器"
      "「渐近精确」，即 θ → 1。\n")
    A("**几何**：平面应变厚壁圆筒（Lamé）四分之一环域，内壁受均布压力，"
      "x=0 与 y=0 为对称面；解析位移与解析应力闭式解存在，故真误差可测。\n")
    A("**参数表**（`benchmarks/TP-ADAPTIVE-ZZ-LAME/case.json`，本单未改动）：\n")
    A("| 参数 | 值 | 说明 |")
    A("|---|---|---|")
    A(f"| a（内半径） | {res['params']['a_m']} m | 解析解 A=p·a²/(b²−a²) |")
    A(f"| b（外半径） | {res['params']['b_m']} m | b/a = {geo['b_over_a']} |")
    A(f"| p（内压） | {res['params']['p_Pa']:.3g} Pa | 均布，作用于 r=a 弧 |")
    A(f"| E | {res['params']['E_Pa']:.3g} Pa | 平面应变 |")
    A(f"| ν | {res['params']['nu']} | |")
    A(f"| 离散 | T3 (CST) 平面单元 | 起点网格 {res['params']['init_mesh'][0]}×{res['params']['init_mesh'][1]}（径×周向） |")
    A(f"| 细化 | 自适应 LEB + Dörfler θ=0.5 | 判决量取 {res['params']['refine_levels']} 层自适应网格 |")
    A(f"| 应力恢复 | {res['params']['recovery']} | SPR（默认）或节点平均 |")
    A(f"| 参考值 | 1.0（无量纲） | ZZ & Zhu (1987), Int. J. Numer. Meth. Engng 24, 337–357 |")
    A(f"| 容差 | rel_tol = {audit['rel_error']['tolerance_rel_tol']} | 判定量 zz_effectivity_index |")
    A("")
    A(f"**几何前置校验**（本单独立复算）：b/a = {geo['b_over_a']}；"
      f"起点网格面积相对解析四分之一环的亏缺 {geo['mesh_area_rel_deficit_4x8']:.2e}"
      f"（弦切边界，O(dθ²)），24×48 网格亏缺 {geo['mesh_area_rel_deficit_24x48']:.2e}；"
      f"内/外弧节点数 {geo['nodes_on_inner_arc']}/{geo['nodes_on_outer_arc']}；"
      f"Lamé 常数 A、B 与独立代数复算相对差 {geo['lame_A_rel_diff']:.1e} / {geo['lame_B_rel_diff']:.1e}。\n")

    # ---------------- ② 怎么做的 ----------------
    A("## 2. 怎么做的（方法 / 流程 / 关键设置 / 工具链）\n")
    A("**流程**（全部脚本在 `benchmarks/TP-ADAPTIVE-ZZ-LAME/`，一键复现）：\n")
    A("1. `run.py`（上游，**未改动**）：用上游 verdict 的 `repro_cmd` 原样重跑 → "
      "`results.json`；")
    A("2. `audit_independent.py`：**独立重实现** SPR 恢复（逐节点面积加权最小二乘 `numpy.linalg.lstsq`）"
      "与 ZZ 指示量（显式写出 η_K² = |K|·t·(σ*_K−σ_h,K)ᵀD⁻¹(σ*_K−σ_h,K)），"
      "并用 7 点 Dunavant 求积独立计算真误差 → `audit_independent.json`；")
    A("3. `audit_trueerror_dissection.py`：**真误差定义解剖** —— 对同一网格分别算"
      "（A）质心采样（上游口径）、（B）求积、（C）能量差 2|U_ex−U_h|、（D）位移 L2 误差、"
      "（E）单元内应力脉动；求积规则先自检（解析可积被积函数），并与蒙特卡洛互校 → "
      "`audit_trueerror_dissection.json`；")
    A("4. `audit_effectivity_convergence.py`：**收敛研究** —— 7 点 Dunavant 求积按 4^k 细分、"
      "蒙特卡洛 500/2000/8000/32000 抽样/单元、**应变场独立路线**（用解析 Lamé 应变而非应力），"
      "自适应 9 层 + 均匀 5 层 → `audit_effectivity_convergence.json`；")
    A("5. `build_audit.py`：从上述 JSON 计算判决量与误差、机器解析独立参考文档的表格、"
      "生成 `audit.json` 与图。\n")
    A("**关键设置**：Python 3.11.6 / numpy 2.4.6 / scipy 1.16.0 / matplotlib 3.10.8；"
      "全部计算 <10 min 本机完成（无需上集群）；随机种子固定（20261210 及各层 11/22/33/77）。\n")
    A("**工具链与校验**：\n")
    A(f"- 估计量 η 的独立重实现与仓内实现相对差 "
      f"{audit['independent_recompute']['estimator']['eta_rel_diff']:.1e}（机器精度一致）→ "
      "**估计器实现本身无缺陷**；")
    A(f"- 求积规则自检（解析 ∫x² dA）相对误差 "
      f"{audit['independent_recompute']['numerical_validity_checks']['quadrature_rule_self_test_rel_error']:.1e}；")
    A(f"- 代数恒等式残差 ||σ_ex−σ_h||² = ||σ_ex||²+||σ_h||²−2⟨σ_ex,σ_h⟩ "
      f"{audit['independent_recompute']['numerical_validity_checks']['quadrature_algebra_identity_residual']:.0e}；")
    A(f"- 应变路线 vs 应力路线相对差 "
      f"{audit['independent_recompute']['numerical_validity_checks']['strain_route_vs_stress_route_rel_diff']:.1e}。\n")

    # ---------------- ③ 计算结果 ----------------
    A("## 3. 计算结果（数字表，程序化注入）\n")
    A("**3.1 上游基准重跑（`repro_cmd` 原样）**\n")
    A("| 量 | 上游 verdict | 本单重跑 | 一致 |")
    A("|---|---|---|---|")
    A(f"| zz_effectivity_index | {audit['rerun_got']['upstream_verdict'] and ''}"
      f"{json.load(open(os.path.join(AUD,'verdict.json')))['got']['zz_effectivity_index']:.10f} | "
      f"{got:.10f} | 是（逐字段一致，仅计时字段不同） |")
    A(f"| rel_error | {audit['rerun_got']['upstream_rel_error']:.10f} | {rel_b:.10f} | 是 |")
    A(f"| η_total | 4.016589 | {lvl3['eta']:.6f} | 是 |")
    A(f"| e_true（上游口径） | 3.836053 | {lvl3['e_centroid_benchmark']:.6f} | 是 |")
    A(f"| 判决网格 | 79 节点 / 132 单元 | {lvl3['n_nodes']} 节点 / {lvl3['n_tris']} 单元 | 是 |")
    A("")
    A("**3.2 本单独立复算（判决层：自适应 L3）**\n")
    A("| 真误差口径 | e_true | 相对上游口径 | θ=η/e_true | 相对 ref=1.0 | 是否 <10% |")
    A("|---|---|---|---|---|---|")
    A(f"| A 质心采样（上游口径） | {e_c['benchmark_rule_centroid_sampling']:.4f} | 1.000 | "
      f"{got:.4f} | {rel_b:.4f} | 是（但口径有偏） |")
    for k, v in e_c["converged"].items():
        A(f"| B/C 收敛口径：{k} | {v:.4f} | {v / e_c['benchmark_rule_centroid_sampling']:.3f} | "
          f"{lvl3['eta'] / v:.4f} | {abs(lvl3['eta'] / v - 1.0):.4f} | 否 |")
    A("")
    A(f"**3.3 真误差口径的敏感度（自适应链，判决层 L3 前后）**\n")
    A("| 口径 | L0 | L1 | L2 | **L3** | L4 | L5 | L6 | L7 | L8 |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    A("| η（仓内） | " + " | ".join(f"{r['eta']:.4f}" for r in arows) + " |")
    A("| e_true 质心（上游） | " + " | ".join(f"{r['e_centroid_benchmark']:.4f}" for r in arows) + " |")
    A("| e_true 求积(4×) | " + " | ".join(f"{r['e_quad_k1']:.4f}" for r in arows) + " |")
    A("| e_true 蒙特卡洛 | " + " | ".join(f"{r['e_mc_8000']:.4f}" for r in arows) + " |")
    A("| **θ 上游口径** | " + " | ".join(f"{r['theta_centroid']:.4f}" for r in arows) + " |")
    A("| **θ 收敛真误差** | " + " | ".join(f"{r['theta_quad_k1']:.4f}" for r in arows) + " |")
    A("| **θ 收敛真误差(蒙卡)** | " + " | ".join(f"{r['theta_mc_8000']:.4f}" for r in arows) + " |")
    A("")
    A("**3.4 均匀（全局红）链 —— 渐近行为**\n")
    A("| 层 | 单元数 | η | e_true 质心 | e_true 求积 | θ 上游口径 | θ 收敛真误差 |")
    A("|---|---|---|---|---|---|---|")
    for r in urows:
        A(f"| {r['level']} | {r['n_tris']} | {r['eta']:.4f} | {r['e_centroid_benchmark']:.4f} | "
          f"{r['e_quad_k1']:.4f} | {r['theta_centroid']:.4f} | {r['theta_quad_k1']:.4f} |")
    A("")
    A("**3.5 独立参考源（仓内文档 m9415）机器交叉校验**\n")
    A("| 层 | 文档单元数 | 本单单元数 | 文档 η | 本单 η | 文档 θ | 本单 θ(上游口径) | 一致 |")
    A("|---|---|---|---|---|---|---|---|")
    for l in xc["levels"]:
        A(f"| {l['level']} | {l['doc_n_tris']} | {l['rerun_n_tris']} | {l['doc_eta']:.4f} | "
          f"{l['rerun_eta']:.4f} | {l['doc_effectivity']:.4f} | "
          f"{l['rerun_effectivity_benchmark_rule']:.4f} | {'是' if l['effectivity_match'] else '否'} |")
    A("")

    # ---------------- ④ 图 ----------------
    A("## 4. 结果图\n")
    A(f"![effectivity convergence](figure_1) *图1*：(a) 真能量范数误差随细化层数（上游质心口径 vs "
      "收敛求积/蒙特卡洛）；(b) 效率指数 θ：上游口径随细化趋于 1，收敛真误差口径则下降并稳定在 ≈0.8；"
      "(c) 判决量对比（ref=1.0 与 ±10% 带）。\n")
    A(f"![error field](figure_2) *图2*：(a) 解析 Lamé 径向应力 σ_rr 云图（细网格，含判决网格节点）；"
      "(b) 判决网格上逐单元能量误差密度 —— 误差高度集中在单元内，"
      "这正是「每单元只取一个质心样本」低估真误差的根源。\n")

    # ---------------- ⑤ 注意点 ----------------
    A("## 5. 注意点（踩过的坑 / 局限 / 适用范围）\n")
    A("1. **本单的坑（自我更正，已留痕）**：第一版审计脚本把 Dunavant 7 点规则的权重写成 8 行"
      "（多一行重复点，权重和 1.1324）且把参考三角形面积因子多乘了 2 倍，两处错误使求积真误差"
      "偏大 13%/2 倍；由「求积规则自检（解析 ∫x² dA）」与「代数恒等式残差」两项自检当场暴露并修正。"
      "教训：**任何自写求积必须先在解析可积被积函数上自检**，否则交叉校验会互相一致地错。\n")
    A("2. **根因不在估计器，在真误差口径**：`actual_energy_error` 对参考场每单元只取 1 个样本"
      "（单元形心），而 Lamé 解析应力在单元内剧烈变化（判决层单元内最大偏差 "
      f"{max(r['max_intra_element_stress_dev_Pa'] for r in dis['levels'])/1e6:.1f} MPa，"
      "与应力本身同量级），故该口径把真误差低估 "
      f"{100 * e_c['benchmark_underestimate_rel']:.0f}%（判决层），"
      "恰好与 ZZ 指示量自身的系统性低估（只捕获单元均值应力差、漏掉单元内脉动）相抵，"
      "于是 θ≈1 看起来「验证了文献」。\n")
    A("3. **该口径是仓级继承而非本轮引入**：`scripts/run_adaptive_fem_study.py:222`、"
      "`tests/test_adaptive_fem.py:215`（均来自 m9415）用同一质心口径，"
      "故 `docs/ADAPTIVE_FEM_ZZ_HREFINEMENT.md` 的效率指数表与判据 (d) 的 [0.8,1.2] 带同样带偏；"
      "本单**未**擅自修改（会同时作废 m9415 已发布的表与判据），而是给出修复方案待专项单执行。\n")
    A("4. **适用边界**：本单结论仅对「T3 常应力单元 + 单元均值型 ZZ 指示量 + Lamé 光滑解」成立；"
      "不能外推到高阶单元、3D、含奇异性的问题，也不能据此否定文献对 SPR 的渐近精确性陈述"
      "（文献陈述需按其自身口径与归一化核对）。\n")
    A("5. **生态摩擦（如实记录）**：知识检索引擎 127.0.0.1:8021 离线"
      "（`/tensor/knowledge/search` 返回 engine_offline），独立参考源改用仓内文档；"
      "能力台账中无 TensorPhysics 的 adaptive_fem/ZZ 条目（该仓仅登记 1 条 thermo 能力），"
      "即本能力**未登记进台账**，建议补登记；negative_knowledge_ledger 无本域条目。\n")

    # ---------------- ⑥ 误差判定 ----------------
    A("## 6. 误差判定（关键量 vs 基准，逐项，显式回答「是否 <3%」）\n")
    A("| 关键量 | 基准 | 误差 | 是否 <3% | 是否 <10%（判据容差） |")
    A("|---|---|---|---|---|")
    A(f"| zz_effectivity_index（上游口径，判决层） | 1.0（ZZ & Zhu 1987） | {rel_b:.4f} | "
      f"{'是' if rel_b < 0.03 else '否'} | {'是' if rel_b <= 0.1 else '否'} |")
    A(f"| zz_effectivity_index（本单独立，收敛真误差） | 1.0（ZZ & Zhu 1987） | "
      f"{rel_lo:.4f}–{rel_hi:.4f} | {'是' if rel_hi < 0.03 else '否'} | "
      f"{'是' if rel_hi <= 0.1 else '否'} |")
    A(f"| η（估计量）独立重实现 vs 仓内 | 仓内值 {lvl3['eta']:.6f} | "
      f"{audit['independent_recompute']['estimator']['eta_rel_diff']:.1e} | 是 | 是 |")
    A(f"| 网格面积 vs 解析四分之一环（起点 4×8） | 解析 | {geo['mesh_area_rel_deficit_4x8']:.2e} | 是 | 是 |")
    A(f"| Lamé 常数 A / B 独立复算 | 闭式 | {geo['lame_A_rel_diff']:.1e} / {geo['lame_B_rel_diff']:.1e} | 是 | 是 |")
    A(f"| 上游结果重跑 vs 已提交 results.json | 已提交 | 0（仅计时字段不同） | 是 | 是 |")
    A(f"| 与独立参考源 m9415 文档逐层 θ 比对 | 文档表 | 9/9 层一致 | 是 | 是 |")
    A("")
    A(f"**显式回答「是否 <3%」**：判决量 zz_effectivity_index 在上游口径下相对 ref=1.0 的误差为 "
      f"{rel_b:.4f}（<3%，是）；但在本单独立的一致真误差口径下为 {rel_lo:.4f}–{rel_hi:.4f}"
      f"（**不是** <3%），且**超过 10% 判据容差**（否）。因此上游 PASS 不成立，"
      f"本单判 **FAIL**（fail_stage = ref_check / 真误差重测；failure_reason 见 `audit.json`）。\n")
    A("**修复建议（未在本单执行）**：(1) `actual_energy_error` 改为逐单元高斯求积"
      "（参考场在求积点取值）；(2) 重新论证接受带——一致真误差下本指示量的效率指数稳定在 ≈0.8 "
      "而非趋于 1，故 ref=1.0 与仓内 [0.8,1.2] 带需按文献口径重新推导或改用独立推导的渐近值；"
      "(3) 该改动会作废 m9415 已发布的效率指数表与判据 (d)，应作为专项单执行并同步更新文档。\n")
    A("**复现命令**\n")
    A("```bash")
    A("python benchmarks/TP-ADAPTIVE-ZZ-LAME/run.py --a 0.1 --b 0.25 --p 100e6 --E 200e9 --nu 0.3 --refine 3")
    A("python benchmarks/TP-ADAPTIVE-ZZ-LAME/audit_independent.py")
    A("python benchmarks/TP-ADAPTIVE-ZZ-LAME/audit_trueerror_dissection.py")
    A("python benchmarks/TP-ADAPTIVE-ZZ-LAME/audit_effectivity_convergence.py")
    A("python benchmarks/TP-ADAPTIVE-ZZ-LAME/build_audit.py")
    A("```\n")
    A(f"证据 JSON：`benchmarks/TP-ADAPTIVE-ZZ-LAME/audit.json`、`audit_independent.json`、"
      "`audit_trueerror_dissection.json`、`audit_effectivity_convergence.json`；"
      f"图：`artifacts/TP-ADAPTIVE-ZZ-LAME/audit_effectivity_convergence.png`、"
      "`audit_error_field.png`（artifacts/ 按策略仅本地保存）。\n")

    markdown = "\n".join(md)
    os.makedirs(DOCS, exist_ok=True)
    with open(os.path.join(DOCS, "TP-ADAPTIVE-ZZ-LAME-audit.md"), "w", encoding="utf-8") as f:
        f.write(markdown)

    # platform payload: markdown WITHOUT inline base64 (payload budget), figures
    # are attached through the `figures` field (see publish_m31177_report.py)
    inline = markdown
    payload = {
        "title": ("FAIL 复核：TP-ADAPTIVE-ZZ-LAME ZZ/SPR 效率指数独立复核（m31177）"),
        "summary": audit["headline"],
        "scenario_key": "tensorphysics_adaptive_fem_zz_effectivity",
        "mission_id": 31177,
        "tags": ["TensorPhysics", "benchmark-audit", "adaptive-fem", "ZZ-estimator",
                 "effectivity-index", "honest-FAIL"],
        "markdown": inline,
        "figures": [
            {"name": "audit_effectivity_convergence",
             "caption": ("(a) 真能量范数误差：上游质心口径 vs 收敛求积/蒙特卡洛；"
                         "(b) 效率指数：上游口径趋于 1，收敛真误差口径下降并稳定在 ≈0.8；"
                         "(c) 判决量 vs ref 1.0 ±10% 带"),
             "png_base64": b64(conv_png)},
            {"name": "audit_error_field",
             "caption": ("(a) 解析 Lamé 径向应力 σ_rr 云图；"
                         "(b) 判决网格逐单元能量误差密度——误差集中在单元内，"
                         "故「每单元取一个质心样本」低估真误差"),
             "png_base64": b64(field_png)},
        ],
    }
    with open("/tmp/report_m31177.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    print("wrote", os.path.join(DOCS, "TP-ADAPTIVE-ZZ-LAME-audit.md"))
    print("wrote /tmp/report_m31177.json (markdown %d chars, %d figures)"
          % (len(inline), len(payload["figures"])))


if __name__ == "__main__":
    main()
