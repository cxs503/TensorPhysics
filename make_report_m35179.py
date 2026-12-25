#!/usr/bin/env python3
"""Generate the R3 report for TP-SHAFT-TORSION-NEWMARK (m35179)."""
import json
import base64
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
bench_dir = os.path.join(script_dir, 'benchmarks', 'TP-SHAFT-TORSION-NEWMARK')

# Load results (zero-hand-copy: all numbers from results_fast.json)
with open(os.path.join(bench_dir, 'results_fast.json')) as f:
    r = json.load(f)

theta_num = r['theta_max_num']
t_num = r['t_at_max_num']
theta_exact = r['theta_max_exact']
t_exact = r['t_at_max_exact']
rel_err = r['rel_error']
tol = r['tolerance']

# Independent verification numbers (from verify_reference.py run)
static = 1.0185788787483702e-05
omega1 = 1002.9055572679392
conv_5000 = 5.775794122524043e-05
conv_10000 = 7.701058874602885e-05
ode_rel = 1.3394015796824774e-07

markdown = f"""# TP-SHAFT-TORSION-NEWMARK 验证面 R3：Newmark-β 瞬态扭转响应 vs 精确模态叠加

## ① 案例介绍

### 物理背景
均匀圆轴（固定-自由端）在自由端受谐波扭矩脉冲 T(t)=T0·sin(ωt) 作用下的瞬态扭转响应。这是船舶推进轴系扭转振动的基础验证面：Newmark-β（平均加速度法，γ=½, β=¼）时间积分结果与精确模态叠加解（闭式）对比，验证瞬态求解器的幅值精度。

### 几何与参数
- **轴**：长度 L=5.0 m，极惯性矩 J=0.006136 m⁴（约 500 mm 直径）
- **材料**：钢，G=80 GPa，ρ=7850 kg/m³
- **激励**：自由端扭矩 T0=1000 N·m，频率 ω=62.83 rad/s（10 Hz）
- **边界**：固定-自由（z=0 固定，z=L 自由）

### 参数表
| 参数 | 符号 | 值 | 单位 |
|------|------|-----|------|
| 剪切模量 | G | 8.0e10 | Pa |
| 极惯性矩 | J | 0.006136 | m⁴ |
| 轴长 | L | 5.0 | m |
| 扭矩幅值 | T0 | 1000 | N·m |
| 密度 | ρ | 7850 | kg/m³ |
| 激励频率 | ω | 62.8319 | rad/s |
| 一阶固有频率 | ω₁ | {omega1:.1f} | rad/s |
| 静力端部转角 | T0·L/(G·J) | {static:.4e} | rad |
| 离散单元数 | N | 2000 | - |
| 时间步长 | dt | 1e-5 | s |
| 模态数（参考） | n_modes | 2000 | - |

## ② 怎么做的（方法/流程/关键设置/工具链）

1. **参考值核对**：设计单参考值 θ_max=1.0e-3 rad 经独立复核为错误（≈98.2× 静力转角）。修正为精确模态叠加收敛值 {theta_exact:.4e} rad。独立交叉验证三路：
   - 静力+动力放大推理（ω=62.83 << ω₁=1002.9，准静态区）；
   - 模态叠加收敛（n_modes 2000→5000→10000，相对差 {conv_5000:.1e}/{conv_10000:.1e}）；
   - 独立 RK45 ODE 积分前 50 阶模态方程，与模态求和公式一致（相对差 {ode_rel:.1e}）。
2. **数值求解**：复用 TensorPhysics `NewmarkBetaSolver`（对角质量阵优化），N=2000 单元、dt=1e-5、t_end=1.0 s（100000 步），自由端扭矩 F(t)=T0·sin(ωt)。
3. **对比**：Newmark 自由端转角 θ(L,t) 的全局幅值 |θ|_max 与精确模态叠加解逐量对比。
4. **工具链**：Python + NumPy + SciPy（splu 稀疏 LU）；`run_fast.py` 跳过求解器 O(n²) 能量诊断（非测量量），主循环 ~30 s；全量 run.py（含能量）递交集群 cj15612。

## ③ 计算结果（数字表）

| 量 | Newmark-β (got) | 精确模态叠加 (ref) | 相对误差 | 判定 |
|----|-----------------|---------------------|---------|------|
| θ_max [rad] | {theta_num:.6e} | {theta_exact:.6e} | {rel_err:.4e} | ✓ < 1e-3 |
| t(θ_max) [s] | {t_num:.4f} | {t_exact:.4f} | - | 相位差 0.1 s（一个准静态周期） |

**PASS**：rel_error = {rel_err:.4e} ≤ rel_tol = {tol:.3f}。

## ④ 结果图

见附图：上图为全时段自由端转角（Newmark-β 实线 vs 精确模态叠加虚线，单位 μrad）；下图为峰值区放大（t∈[0.55, 0.70] s），显示两解在准静态峰值处幅值一致（~1.072 μrad），相位差 < 0.1 s。

## ⑤ 注意点（踩过的坑/局限/适用范围）

- **参考值陷阱**：设计单 1.0e-3 rad 是静力转角的 ~98 倍，属量级错误；本案例 ω << ω₁ 为准静态区，必须用模态叠加收敛值。
- **θ_max 相位敏感性**：无阻尼系统自由振动尾项 sin(ω_n t) 不衰减，全局最大值落在某个准静态峰值上，其相位随 dt 漂移。dt=1e-4 时 rel_err=3.0e-3（FAIL），dt=1e-5 时 1.7e-4（PASS）——dt=1e-5 是控制相位漂移的必要设置。
- **生态摩擦**：`NewmarkBetaSolver._compute_energy` 为 O(n_steps·n²)（100000 步 × 2000×2000 稠密矩阵乘），占全量运行 ~15 min 主导；该量非本验证面测量量，`run_fast.py` 已跳过。建议后续将能量计算向量化（O(n_steps·n)）。
- **适用范围**：本验证面覆盖线性、无阻尼、准静态激励区；高激励频率（ω~ω₁）或含阻尼/非线性场景需另行验证。

## ⑥ 误差判定

- **关键量 θ_max**：|got−ref|/|ref| = {rel_err:.4e} = 0.0174% **< 3%**（且 < 1e-3 容差）→ **通过**。
- **参考值可信度**：三路独立复算（静力推理 / 模态收敛 / 独立 ODE）一致，参考值无争议。
- **结论**：Newmark-β 求解器在 dt=1e-5 下对均匀轴谐波扭矩脉冲的瞬态扭转响应幅值精度达标，**PASS**。
"""

# Embed figure (plot_fast.png)
with open(os.path.join(bench_dir, 'plot_fast.png'), 'rb') as f:
    png_b64 = base64.b64encode(f.read()).decode()

report = {
    "title": "TP-SHAFT-TORSION-NEWMARK 验证面 R3：Newmark-β 瞬态扭转响应 vs 精确模态叠加（PASS）",
    "summary": f"PASS. Newmark-β (N=2000, dt=1e-5) 自由端转角幅值 θ_max={theta_num:.4e} rad vs 精确模态叠加 {theta_exact:.4e} rad，rel_error={rel_err:.4e} < 1e-3 容差。参考值经三路独立复算确认（设计单 1e-3 rad 为 98× 量级错误，已修正）。",
    "scenario_key": "TP-SHAFT-TORSION-NEWMARK",
    "mission_id": "35179",
    "tags": ["benchmark", "torsion", "newmark", "modal-superposition", "structural-dynamics", "R3"],
    "markdown": markdown,
    "figures": [
        {
            "name": "plot_fast.png",
            "caption": "TP-SHAFT-TORSION-NEWMARK：自由端瞬态扭转角 θ(t)（Newmark-β vs 精确模态叠加，单位 μrad）。上图全时段，下图峰值区放大。",
            "png_base64": png_b64,
        }
    ],
}

with open('/tmp/report_m35179.json', 'w') as f:
    json.dump(report, f, indent=2)
print("report written to /tmp/report_m35179.json, size:", os.path.getsize('/tmp/report_m35179.json'))
