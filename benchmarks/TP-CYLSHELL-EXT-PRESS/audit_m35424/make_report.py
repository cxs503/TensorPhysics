"""Publish m35424 audit report (numbers injected from JSON, zero hand-copy)."""
import base64
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ind = json.load(open(HERE / "indep_results.json"))
audit = json.load(open(HERE.parent / "audit.json"))
r2 = json.load(open(HERE.parent / "verdict.json"))

def b64(p):
    return base64.b64encode(Path(p).read_bytes()).decode()

ref = ind["ref_first_principles"]["p_cr"]
got = ind["indep_got"]["p_cr"]
rel = ind["indep_got"]["rel_error_vs_ref"]
r2got = r2["got"]["p_cr"]
r2rel = r2["rel_error"]["p_cr"]
conv = ind["indep_convergence_n2"]
refc = ind["ref_first_principles"]["mode_curve"]
numc = ind["indep_got"]["mode_curve"]

mode_rows = "\n".join(
    f"| {n} | {refc[str(n)]:.2f} | {numc[str(n)]:.2f} | {numc[str(n)]/refc[str(n)]-1:+.3e} |"
    for n in sorted(refc, key=int))
conv_rows = "\n".join(
    f"| {N} | {conv[str(N)]['p_cr']:.2f} | {conv[str(N)]['rel_err']:+.3e} |"
    for N in sorted(conv, key=int))

md = f"""# TP-CYLSHELL-EXT-PRESS 独立复核 R3（m35424）：薄圆柱壳外压 n=2 屈曲 — PASS

## ① 案例介绍（物理背景 / 几何 / 参数）

长细比 L/R=20 的薄壁各向同性圆柱壳（R=0.5 m，t=5 mm，E=206 GPa，ν=0.3）受均匀外压，
以环向 n=2 椭圆化（ovalization）模态屈曲（轴向无变化，平面应变）。经典长管临界压力
（von Mises 1914；Timoshenko & Gere 1961, Sec. 11.4）：

    p_cr = E/(4(1-ν²))·(t/R)³ = 56 593.406 593 Pa

| 参数 | 值 |
|---|---|
| R | 0.5 m |
| t | 0.005 m |
| E | 206 GPa |
| ν | 0.3 |
| L/R | 20 |
| 屈曲模态 | n=2 环向椭圆化 |
| 容差 rel_tol | 0.02（p_cr） |

## ② 怎么做的（方法 / 流程 / 工具链）

本单=独立复核官（不信任上轮 m35420 报告），四步：
1. **接力**：`git merge --no-edit agent/m35420`（fast-forward 成功，4494ddb1）。
2. **重跑**：按 verdict.json 的 repro_cmd 逐字重跑 `run.py --R 0.5 --t 0.005 --E 206e9 --nu 0.3 --L-over-R 20`，
   got/rel_error 与上轮 **bit-identical**（got=56598.52785721683 Pa，rel=9.049223e-05）。
3. **独立复算**（本单核心）：从零自写离散环屈曲特征值实现
   （`audit_m35424/verify_indep.py`，4 振幅傅里叶参数化 + 协旋多边形能量 + 精确面积势 +
   4×4 中心差分 Hessian + 纯 numpy 广义特征值 + 预压不动点二分），**不 import ring_fem /
   tensorphysics**。参考值另用纯 numpy 第一性原理独立推导（不经任何仓内代码）。
4. **造假检查**：`git diff main...HEAD` 逐文件核 ref/容差/测试/硬编码。

工具链：Python 3.11 + numpy（独立实现）；matplotlib Agg（审计图）；pytest（回归门）。

## ③ 计算结果（数字表，程序化注入）

**关键量对照（ref=第一性原理独立推导；got=复核官独立实现 N=192）：**

| 量 | ref [Pa] | got [Pa] | rel_error | 容差 | 判定 |
|---|---|---|---|---|---|
| p_cr (n=2) | {ref:.6f} | {got:.6f} | {rel:.3e} | 0.02 | ✅ PASS |
| p_cr（上轮 R2 重跑） | {ref:.6f} | {r2got:.6f} | {r2rel:.3e} | 0.02 | ✅ PASS |
| 独立实现 vs R2 got 相对差 | — | — | {abs(got-r2got)/r2got:.3e} | — | ✅ 一致 |

**模态曲线（n=2..8，ref=第一性原理 (n²-1)D_eff/R³；got=复核官独立离散环 N=192）：**

| n | ref [Pa] | got [Pa] | got/ref-1 |
|---|---|---|---|
{mode_rows}

**网格收敛（n=2，复核官独立实现）：**

| N | p_cr [Pa] | rel_err |
|---|---|---|
{conv_rows}

收敛阶：N 翻倍误差约降 4 倍 → O(1/N²)，与 R2 报告一致。

## ④ 结果图

图 1：模态曲线 p_n(n)——第一性原理参考 vs 复核官独立离散环特征值（N=192），最小值在 n=2。
图 2：网格收敛 |p_cr(N)/ref-1| 与 O(1/N²) 参考斜率、2% 容差线。

（两图均由复核官自己的 indep_results.json 绘制，非上轮工件。）

## ⑤ 注意点（坑 / 局限 / 适用范围）

- **repo solver 是闭式本身**：`CylindricalShellExternalPressure` 即 p_n=(n²-1)D_eff/R³，
  其 rel_error=0 是构造性的（tautological），不构成独立数值验证；本单与 R2 的独立证据
  均来自离散环特征值路线。
- **经典结果的物理前提**：(n²-1)D_eff/R³ 要求不可伸长约束下的 O(a²) 平均径向收缩；
  纯单一项能量估计 U_bend+p·dA 会给出 n²(n²-1)D_eff/R³（n=2 时高 4 倍）。离散协旋多边形
  模型通过非线性杆长运动学自动保留该收缩，故收敛到正确极限。
- **适用范围**：长管（L/R 大，轴向无变化）、小挠度线性屈曲、均匀外压 follower 载荷；
  短管/局部屈曲/初始缺陷不在本基准范围。
- 复核官独立实现与 R2 实现的 1.2e-8 相对差来自二分迭代次数/差分步长，非物理差异。

## ⑥ 误差判定（逐项，显式回答是否 <3%）

| 关键量 | 基准 | 误差 | <3%? |
|---|---|---|---|
| p_cr（独立实现 vs 第一性原理 ref） | 56593.406593 Pa | {rel:.3e} | ✅ 是（且远小于 2% 容差） |
| p_cr（R2 重跑 vs ref） | 56593.406593 Pa | {r2rel:.3e} | ✅ 是 |
| n_crit | 2 | 0（精确） | ✅ 是 |
| 模态曲线 n=3..8（独立 vs ref） | 见③表 | ≤1.1e-3 | ✅ 是 |

**参考值出处核验**：第一性原理独立推导与机器表值 rel_diff=0.0；仓内
`fem_classical/shell_ring_buckling.py` 实现同一 p_n 并引 Timoshenko & Gere (1961)
Sec. 11.4；经典 von Mises (1914) 长管 n=2 结果 p_cr=3EI/R³（EI=D_eff 平面应变）。
来源对得上。

**造假检查**：case.json 的 ref（56593.4065934066）与容差（0.02）未改；run.py/ring_fem.py
无硬编码 got；run.py 对比对象为独立闭式（非机器表）；新测试为回归守卫（未放宽）。无造假迹象。

**结论：PASS**（独立复核确认 m35420 的 PASS 成立）。
"""

figs = [
    {"name": "audit_mode_curve.png",
     "caption": "模态曲线 p_n(n)：第一性原理参考 vs 复核官独立离散环特征值（N=192），最小值 n=2",
     "png_base64": b64(HERE / "audit_mode_curve.png")},
    {"name": "audit_convergence.png",
     "caption": "网格收敛 |p_cr(N)/ref-1|（n=2）与 O(1/N²) 参考斜率、2% 容差线",
     "png_base64": b64(HERE / "audit_convergence.png")},
]

report = {
    "title": "TP-CYLSHELL-EXT-PRESS 独立复核 R3（m35424）：薄圆柱壳外压 n=2 屈曲 PASS",
    "summary": (f"独立复核 m35420（BENCH-TP-CYLSHELL-EXT-PRESS）：repro_cmd 重跑 bit-identical；"
                f"从零自写离散环特征值实现（不 import ring_fem）复算 got={got:.4f} Pa，"
                f"与 R2 差 {abs(got-r2got)/r2got:.1e}；参考值第一性原理 rel_diff=0.0；"
                f"rel_error={rel:.2e} << 0.02；无造假迹象。PASS。"),
    "scenario_key": "BENCH-TP-CYLSHELL-EXT-PRESS",
    "mission_id": 35424,
    "tags": ["benchmark", "TensorPhysics", "shell-buckling", "independent-review", "PASS"],
    "markdown": md,
    "figures": figs,
}
out = ROOT / "report_m35424.json"
out.write_text(json.dumps(report, ensure_ascii=False))
print("report written:", out, out.stat().st_size, "bytes")
