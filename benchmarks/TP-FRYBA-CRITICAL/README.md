# TP-FRYBA-CRITICAL — Simply-supported beam under moving load at critical speed: Newmark response vs Fryba modal series

## 1. 问题

Undamped simply-supported Euler-Bernoulli beam under a moving point force P at constant speed V = V_cr (critical speed where W_1 = omega_1): verify mid-span displacement time history against the exact Fryba (1972) modal series solution including the resonance limit.

主判据：共振时刻 t = pi/(2*omega_1) 的跨中位移（此时载荷恰在跨中 x = L/2），闭式 u = P/(2*M_1*omega_1^2)；参考出处 Fryba (1999) §3.2.3 模态级数的共振极限。

## 2. 参数表

| 参数 | 值 | 单位 |
|---|---|---|
| L | 100 | m |
| P | 5000 | N |
| EI | 1000000000 | N·m² |
| rhoA | 1000 | kg/m |
| V（输入） | 31.4159265359 | m/s |
| V_cr（计算） | 31.4159265359 | m/s |
| t_end | 5 | s |
| dt | 0.01 | s |
| n_modes | 20 | - |
| 边界 | simply-supported at x=0 and x=L | - |
| x_entry | 0 | m |

## 3. 参考值表（含出处）

| 量 | 参考值 | 单位 | 出处 |
|---|---|---|---|
| midspan_displacement_at_resonance | 0.051329911273 | m | Fryba, Vibration of Solids and Structures under Moving Loads, 2nd ed., 1999, §3.2.3: at critical speed V_cr = omega_1 L / pi, the first-mode response grows linearly in time: q_1(t) = (P / (2 M_1 omega_1)) * [sin(omega_1 t)/omega_1 - t cos(omega_1 t)]; mid-span u(L/2, t) = q_1(t) * sin(pi/2) = q_1(t); at t = pi/(2*omega_1), u = P / (2 M_1 omega_1^2) |
| critical_speed | 31.4159265359 | m/s | Fryba (1999) §3.2.3: V_cr = omega_1 L / pi = (pi/L) * sqrt(EI/rhoA) |

STEP-0 独立复算（run.py 内，不用仓内求解器）：omega_1 = 0.986960440109 rad/s（rel err 0），M_1 = 50000 kg（rel err 0），t_res = 1.59154943092 s，载荷位置 x = 50 m = L/2。

## 4. 容差

- 判据量：midspan_displacement_at_resonance
- rel_tol = 0.03

## 5. ref vs got 对照表（数字全部注入自 verdict.json）

| 量 | ref | got | rel_error | 容差 3% |
|---|---|---|---|---|
| critical_speed (m/s) | 31.4159265359 | 31.4159265359 | 6.57031918197e-14 | PASS |
| midspan_displacement_at_resonance (m) | 0.0513299112734 | 0.0512059526874 | 0.00241493863743 | PASS |
| full_response_at_resonance (m) | 0.0533237804978 | 0.0533180409592 | 0.000107635627328 | PASS |
| peak_midspan_displacement (m) | 0.161256913404 | 0.161251580058 | 3.30736000962e-05 | PASS |

次级时间历程：max rel err（|u|>=1% peak）= 0.00559156346561，max abs err = 3.17998652365e-05 m；高阶奇模态在共振时刻贡献 3.88441977577%（报告量，非判据量）。无阻尼功率平衡残差 3.3450922772e-05。

## 6. 收敛性 / 敏感性（注入自 results.json）

| 扰动 | 基线 | 扰动后 | 相对变化 |
|---|---|---|---|
| dt 0.01 -> 0.005 s | q1 = 0.0512059526874 m | q1 = 0.0512064918275 m | 1.05288548639e-05 |
| n_modes 20 -> 40 | full-res = 0.0533180409592 m | full-res = 0.0533199253437 m | 3.53423416253e-05 |
| 解析项数 20 -> 100 | full-res = 0.0533237804978 m | full-res = 0.0533258797045 m | 3.93671772696e-05 |

## 7. 复现

```bash
python benchmarks/TP-FRYBA-CRITICAL/run.py --P 5000 --L 100 --EI 1e9 --rhoA 1000 --V 31.4159265359 --t_end 5 --dt 0.01 --n_modes 20
```

运行时长：0.487543279305 s（本机单核，含 3 组敏感性重算）。

## 8. 图

- `fig_midspan_timehistory.png` — 跨中位移时间历程：Newmark 20 模态 vs Fryba 20 项级数（make_figure.py）
- `fig_r1_review.png` — R1 独立复核图（make_r1_figure.py）

## 9. 局限

- 无阻尼假设：真实结构存在阻尼，共振响应有界；本案例验证的是数值方法对 Fryba 无阻尼级数（含共振极限）的复现能力。
- 判据在时间网格最近点 t = 1.59 s 取值（t_res = 1.59154943092 s），主误差 0.002415 中约 0.002401 来自网格偏移，积分器误差仅 ~1.4e-05（R1 复核 error_decomposition）。
- 次级全响应比较中高阶奇模态在共振时刻贡献 ~3.88%（报告量，非判据量）。
- 参考值出处：Fryba (1999) §3.2.3；R1 独立复核（m32383）用纯数学推导 + 独立 scipy RK45 + 从零手写 Newmark 三路交叉验证，bit 级确定。

## 10. 工件

| 文件 | 说明 |
|---|---|
| case.json | 案例参数与参考值规格 |
| spec.json | TensorBench 契约（benchmark/workload/metrics/acceptance） |
| run.py | 一键复现，写 results.json / verdict.json / result.json |
| result.json | TensorBench benchmark-result.schema.json 合规运行记录 |
| results.json | 全量数值结果（零手抄源） |
| verdict.json | 判据与结论 |
| audit.json | R1 独立复核记录（m32383） |
| make_readme.py | 本 README 生成器 |

