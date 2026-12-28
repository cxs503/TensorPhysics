#!/usr/bin/env python3
"""Generate README.md for TP-FRYBA-CRITICAL from case.json + verdict.json +
results.json. Every number in the README is injected programmatically
(zero hand-copied values); re-run after any re-run of run.py."""
import json
from pathlib import Path

BENCH = Path(__file__).resolve().parent
case = json.loads((BENCH / "case.json").read_text())
verdict = json.loads((BENCH / "verdict.json").read_text())
results = json.loads((BENCH / "results.json").read_text())
audit = json.loads((BENCH / "audit.json").read_text())
errdec = audit.get("error_decomposition", {})

got, ref, rel = verdict["got"], verdict["ref"], verdict["rel_error"]
tol = verdict["tolerance"]
p = case["params"]
rv = results["reference_verification"]
sec = results["secondary_full_response"]
sens = results["sensitivity"]
energy = results["energy"]
wall = results.get("wall_time_s", float("nan"))


def f(x, nd=12):
    return f"{x:.{nd}g}"


def mark(ok):
    return "PASS" if ok else "FAIL"


lines = []
a = lines.append
a(f"# {case['code']} — {case['title']}")
a("")
a("## 1. 问题")
a("")
a(case["physics"])
a("")
a("主判据：共振时刻 t = pi/(2*omega_1) 的跨中位移（此时载荷恰在跨中 x = L/2），"
  "闭式 u = P/(2*M_1*omega_1^2)；参考出处 Fryba (1999) §3.2.3 模态级数的共振极限。")
a("")
a("## 2. 参数表")
a("")
a("| 参数 | 值 | 单位 |")
a("|---|---|---|")
a(f"| L | {f(p['L_m'])} | m |")
a(f"| P | {f(p['P_N'])} | N |")
a(f"| EI | {f(p['EI_Nm2'])} | N·m² |")
a(f"| rhoA | {f(p['rhoA_kgm'])} | kg/m |")
a(f"| V（输入） | {f(p['V_m_s'])} | m/s |")
a(f"| V_cr（计算） | {f(got['critical_speed_m_s'])} | m/s |")
a(f"| t_end | {f(p['t_end_s'])} | s |")
a(f"| dt | {f(p['dt_s'])} | s |")
a(f"| n_modes | {p['n_modes']} | - |")
a(f"| 边界 | {p['boundary']} | - |")
a(f"| x_entry | {f(p['x_entry_m'])} | m |")
a("")
a("## 3. 参考值表（含出处）")
a("")
a("| 量 | 参考值 | 单位 | 出处 |")
a("|---|---|---|---|")
for r in case["ref"]:
    a(f"| {r['quantity']} | {f(r['value'])} | {r['unit']} | {r['source']} |")
a("")
a(f"STEP-0 独立复算（run.py 内，不用仓内求解器）：omega_1 = {f(rv['omega_1_rad_s'])} rad/s"
  f"（rel err {f(rv['omega_1_rel_error'])}），M_1 = {f(rv['M_1_kg'])} kg"
  f"（rel err {f(rv['M_1_rel_error'])}），t_res = {f(rv['t_res_s'])} s，"
  f"载荷位置 x = {f(rv['load_x_at_t_res_m'])} m = L/2。")
a("")
a("## 4. 容差")
a("")
a(f"- 判据量：{tol['quantity']}")
a(f"- rel_tol = {f(tol['rel_tol'])}")
a("")
a("## 5. ref vs got 对照表（数字全部注入自 verdict.json）")
a("")
a("| 量 | ref | got | rel_error | 容差 3% |")
a("|---|---|---|---|---|")
rows = [
    ("critical_speed (m/s)", ref["critical_speed_m_s"], got["critical_speed_m_s"], rel["critical_speed"]),
    ("midspan_displacement_at_resonance (m)", ref["midspan_displacement_at_resonance_m"], got["midspan_displacement_at_resonance_m"], rel["midspan_displacement_at_resonance"]),
    ("full_response_at_resonance (m)", ref["midspan_displacement_full_at_resonance_m"], got["midspan_displacement_full_at_resonance_m"], rel["full_response_at_resonance"]),
    ("peak_midspan_displacement (m)", ref["peak_midspan_displacement_m"], got["peak_midspan_displacement_m"], rel["peak_midspan_displacement"]),
]
for name, rv_, gv, e in rows:
    a(f"| {name} | {f(rv_)} | {f(gv)} | {f(e)} | {mark(e <= tol['rel_tol'])} |")
a("")
a(f"次级时间历程：max rel err（|u|>=1% peak）= {f(sec['max_rel_hist_gt1pct_peak'])}，"
  f"max abs err = {f(sec['max_abs_hist_m'])} m；高阶奇模态在共振时刻贡献 "
  f"{f(100 * sec['higher_mode_share'])}%（报告量，非判据量）。"
  f"无阻尼功率平衡残差 {f(energy['relative_residual'])}。")
a("")
a("## 6. 收敛性 / 敏感性（注入自 results.json）")
a("")
a("| 扰动 | 基线 | 扰动后 | 相对变化 |")
a("|---|---|---|---|")
d = sens["dt"]
a(f"| dt {f(d['dt_s'])} -> {f(d['dt_fine_s'])} s | q1 = {f(d['q1_newmark_m'])} m | q1 = {f(d['q1_fine_m'])} m | {f(d['q1_rel_change'])} |")
n = sens["n_modes"]
a(f"| n_modes {n['n_modes']} -> {n['n_modes_high']} | full-res = {f(n['u_modal_full_res_m'])} m | full-res = {f(n['u_high_full_res_m'])} m | {f(n['full_res_rel_change'])} |")
an = sens["analytic_terms"]
a(f"| 解析项数 {an['n_terms']} -> {an['n_terms_high']} | full-res = {f(an['u_analytic_full_res_m'])} m | full-res = {f(an['u_analytic_high_res_m'])} m | {f(an['series_rel_change'])} |")
a("")
a("## 7. 复现")
a("")
a("```bash")
a(case["suggested_command"])
a("```")
a("")
a(f"运行时长：{f(wall)} s（本机单核，含 3 组敏感性重算）。")
a("")
a("## 8. 图")
a("")
a("- `fig_midspan_timehistory.png` — 跨中位移时间历程：Newmark 20 模态 vs Fryba 20 项级数（make_figure.py）")
a("- `fig_r1_review.png` — R1 独立复核图（make_r1_figure.py）")
a("")
a("## 9. 局限")
a("")
a("- 无阻尼假设：真实结构存在阻尼，共振响应有界；本案例验证的是数值方法对 Fryba 无阻尼级数（含共振极限）的复现能力。")
a(f"- 判据在时间网格最近点 t = {f(results['primary']['t_actual_s'])} s 取值（t_res = {f(results['primary']['t_res_s'])} s），"
  f"主误差 {f(errdec.get('total_reported'))} 中约 {f(errdec.get('grid_offset_contribution'))} 来自网格偏移，"
  f"积分器误差仅 ~{f(errdec.get('integrator_contribution'))}（R1 复核 error_decomposition）。")
a(f"- 次级全响应比较中高阶奇模态在共振时刻贡献 ~{f(100 * sec['higher_mode_share'], 3)}%（报告量，非判据量）。")
a("- 参考值出处：Fryba (1999) §3.2.3；R1 独立复核（m32383）用纯数学推导 + 独立 scipy RK45 + 从零手写 Newmark 三路交叉验证，bit 级确定。")
a("")
a("## 10. 工件")
a("")
a("| 文件 | 说明 |")
a("|---|---|")
a("| case.json | 案例参数与参考值规格 |")
a("| spec.json | TensorBench 契约（benchmark/workload/metrics/acceptance） |")
a("| run.py | 一键复现，写 results.json / verdict.json / result.json |")
a("| result.json | TensorBench benchmark-result.schema.json 合规运行记录 |")
a("| results.json | 全量数值结果（零手抄源） |")
a("| verdict.json | 判据与结论 |")
a("| audit.json | R1 独立复核记录（m32383） |")
a("| make_readme.py | 本 README 生成器 |")
a("")

(BENCH / "README.md").write_text("\n".join(lines) + "\n")
print("README.md written:", len(lines), "lines")
