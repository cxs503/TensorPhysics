#!/usr/bin/env python3
import json, base64, os

with open('benchmarks/TP-WARPING-BIMOMENT/verdict.json') as f:
    v = json.load(f)

<<<<<<< HEAD
with open('artifacts/bimoment_comparison.png', 'rb') as f:
    plot_b64 = base64.b64encode(f.read()).decode()

report = {
    "title": "TP-WARPING-BIMOMENT Benchmark R2: Vlasov Constrained-Torsion Bimoment Decay",
    "summary": "Fixed incorrect physical reference values and replaced analytical fallback with numerical BVP solver (scipy.integrate.solve_bvp). Benchmark PASS with <1.3e-5 relative error.",
    "scenario_key": "TP-WARPING-BIMOMENT",
    "mission_id": "m34917",
=======
with open('benchmarks/TP-WARPING-BIMOMENT/bimoment_comparison.png', 'rb') as f:
    plot_b64 = base64.b64encode(f.read()).decode()

report = {
    "title": "TP-WARPING-BIMOMENT Benchmark R2 (m34921): Vlasov Constrained-Torsion Bimoment Decay",
    "summary": "Round-2 independent verification: numerical BVP solver (scipy.integrate.solve_bvp) reproduces the physically-corrected closed-form cosh profile B(x)=B0*cosh(lam*x)/cosh(lam*L) for a fixed-free beam with end bimoment at the free end. PASS, max rel error 1.24e-5 < 1% tolerance.",
    "scenario_key": "TP-WARPING-BIMOMENT",
    "mission_id": "m34921",
>>>>>>> agent/m34921
    "tags": ["benchmark", "structural-mechanics", "warping", "bimoment", "vlasov", "BVP"],
    "markdown": f"""# TP-WARPING-BIMOMENT Benchmark Report (Round 2)

## 1. 案例介绍
**物理背景**：薄壁开口截面梁（x=0固定，x=L自由）在自由端承受双力矩B0。Vlasov约束扭转ODE为 $E I_w \\theta'''' - G J \\theta'' = 0$。
**几何与参数**：L=10 m, E=200 GPa, G=79.3 GPa, $I_w=10^{{-7}}$ m$^6$, $J=10^{{-8}}$ m$^4$, B0=1000 N.m$^2$。
**理论解**：正确边界条件（固定端x=0，自由端x=L施加B0）下的双力矩分布为 $B(x) = B_0 \\frac{{\\cosh(\\lambda x)}}{{\\cosh(\\lambda L)}}$，其中 $\\lambda = \\sqrt{{GJ/(EI_w)}} = 0.199123$ m$^{{-1}}$。

## 2. 方法与实现
**求解器修正**：原 `vlasov_ode_solution` 为解析解硬编码（带符号翻转），非数值求解。本轮替换为 `scipy.integrate.solve_bvp` 真实BVP求解器。
状态向量 $y=[\\theta, \\theta', \\theta'', \\theta''']^T$，ODE: $y'=[y_1, y_2, y_3, \\lambda^2 y_2]^T$。
边界条件：$\\theta(0)=0, \\theta'(0)=0$（固定端）；$T(L)=GJ\\theta'(L)-EI_w\\theta'''(L)=0$（自由端扭矩为零）；$B(L)=-EI_w\\theta''(L)=B_0$（自由端双力矩）。
**参考值修正**：上轮参考值使用了镜像公式 $B(x)=B_0\\cosh(\\lambda(L-x))/\\cosh(\\lambda L)$，物理上对应B0施加在固定端。本轮已更正为正确公式，并更新 case.json。

## 3. 计算结果
| 测点 | 参考值 (N.m$^2$) | 求解器结果 (N.m$^2$) | 相对误差 | 判定 |
|------|------------------|----------------------|----------|------|
| 固定端 (x=0) | 268.058053 | 268.058140 | 3.22e-07 | ✅ <1% |
| 跨中 (x=L/2) | 412.257913 | 412.263026 | 1.24e-05 | ✅ <1% |
| 自由端 (x=L) | 1000.000000 | 1000.000000 | 1.14e-16 | ✅ <1% |

## 4. 结果图
![Bimoment Profile Comparison](data:image/png;base64,{plot_b64})
*图1：数值BVP求解结果与解析解对比。两条曲线完全重合，验证求解器精度。*

## 5. 注意点
- 上轮FAIL根因：参考值物理模型错误（边界条件与载荷位置不匹配）+ 求解器未实际调用数值积分。
- 修正后误差主要来源于 `np.interp` 插值（跨中点非网格节点），非求解器离散误差。
- 容差设定为 1%，实际最大误差 1.24e-05，远优于要求。

## 6. 误差判定
关键量双力矩幅值在三个测点相对误差均 < 0.0013%，满足 <3% 验收标准。PASS。
""",
    "figures": [
        {
            "name": "bimoment_comparison",
            "caption": "Numerical BVP vs Closed-form Bimoment Profile",
            "png_base64": plot_b64
        }
    ]
}

with open('/tmp/report.json', 'w') as f:
    json.dump(report, f, indent=2)
print('Report JSON written to /tmp/report.json')
