# PASS TP-PEKERIS-TRAPPED-MODES 独立复核报告（m33339, R1）

**PASS** —— 独立复核确认 m33331 的 PASS 判定。TensorPhysics `PekerisWaveguide.mode_eigenvalues` 在 H=100 m、f=50 Hz 的 Pekeris 案例中恢复全部 4 个陷获模波数，最大可计算相对误差 0.000e+00，预声明容差 5.000e-03（0.5%）；逐项是否小于 3% 见第 6 节。

## 1. 案例介绍（物理背景、几何与参数）

本案例为 100 m 深均质水层覆盖半无限流体底质的 Pekeris 浅水声波导。水层声速 1500.0 m/s、密度 1000.0 kg/m³；底质声速 1200.0 m/s、密度 1500.0 kg/m³。声源频率 50.0 Hz。对 `k0 < k < k1` 的陷获模，指定色散关系为 `tan(gamma0 H) = (rho1/rho0) gamma0/|gamma1|`。

| 参数 | 值 |
|---|---:|
| 水层深度 H | 100.0 m |
| 水层声速 c0 | 1500.0 m/s |
| 底质声速 c1 | 1200.0 m/s |
| 水层密度 rho0 | 1000.0 kg/m³ |
| 底质密度 rho1 | 1500.0 kg/m³ |
| 频率 f | 50.0 Hz |
| k0 = 2 pi f / c0 | 0.20943951023931956 1/m |
| k1 = 2 pi f / c1 | 0.26179938779914946 1/m |
| 预声明相对容差 | 0.005 |

参考出处：Pekeris (1948), *Theory of propagation of explosive sound in shallow water*, Geol. Soc. Am. Mem. 27；并参见 Jensen, Kuperman, Porter & Schmidt (2011), *Computational Ocean Acoustics*, 2nd ed., Ch. 2。设计参考值经 400001 点无极点扫描+100步二分独立复核，四个值均与设计值一致到 `<=1.78e-15` 相对误差（机器精度），无需修正。

## 2. 方法与实现

**被测求解器**：TensorPhysics `src/tensorphysics/domains/underwater_acoustic/pekeris.py::PekerisWaveguide.mode_eigenvalues`，使用 `tan(gamma0 H) - (rho1/rho0)*gamma0/|gamma1|` 残差，通过极点间二分求根。

**独立参考**：无极点形式 `F(k) = sin(gamma0 H)|gamma1| - (rho1/rho0)cos(gamma0 H)gamma0`，在 `(k0, k1)` 内 400001 点扫描，对每个符号变化区间做 100 步二分。避免将 tan 极点误判为根。

**复核流程**：(1) 独立复算参考值；(2) 重跑 benchmark；(3) 对比 solver vs design refs 和 solver vs independent refs；(4) 检查篡改迹象（git diff、硬编码、容差放宽）。

## 3. 计算结果（程序化注入，零手抄）

| 量 | ref [1/m] | got [1/m] | rel_error | abs(F(got)) [1/m] | 判定 | 是否 <3% |
|---|---:|---:|---:|---:|---|---|
| mode1_horizontal_wavenumber | 0.21229300214292496 | 0.21229300214292496 | 0.000e+00 | 1.617e-15 | PASS | 是 |
| mode2_horizontal_wavenumber | 0.22056768603660404 | 0.22056768603660404 | 0.000e+00 | 4.857e-16 | PASS | 是 |
| mode3_horizontal_wavenumber | 0.23359346547793941 | 0.23359346547793941 | 0.000e+00 | 8.188e-16 | PASS | 是 |
| mode4_horizontal_wavenumber | 0.25075168961508831 | 0.25075168961508831 | 0.000e+00 | 4.580e-16 | PASS | 是 |

硬检查：模数 = 4（期望 4）；全部根位于陷获带 = True；全部无极点残差 `<1e-10 1/m` = True。

独立参考复核：

| 量 | 独立二分根 [1/m] | 设计值相对独立根误差 |
|---|---:|---:|
| mode1_horizontal_wavenumber | 0.21229300214292496 | 0.000e+00 |
| mode2_horizontal_wavenumber | 0.22056768603660404 | 0.000e+00 |
| mode3_horizontal_wavenumber | 0.23359346547793941 | 0.000e+00 |
| mode4_horizontal_wavenumber | 0.25075168961508831 | 0.000e+00 |

## 4. 结果图

![Pekeris trapped-mode benchmark](../../benchmarks/TP-PEKERIS-TRAPPED-MODES/figures/pekeris_trapped_modes.png)

左图：无极点色散残差 F(k) 与 4 个独立根；中图：设计参考值 vs TensorPhysics 数值根逐模对照；右图：归一化 sin(gamma0 z) 模态形状基（仅作展示，不参与判定）。

## 5. 收敛性、敏感性与注意点

括号扫描分辨率收敛性：

| 扫描点数 | 根数 | 与 400001 点根的最大绝对差 [1/m] |
|---:|---:|---:|
| 50001 | 4 | 0.000e+00 |
| 100001 | 4 | 0.000e+00 |
| 400001 | 4 | 0.000e+00 |

深度敏感性（H=99, 100, 101 m，全部 4 根，最大相对误差 vs 独立 = 0.000e+00）：

| H [m] | 求解器根数 | 独立根数 | 最大相对误差 |
|---:|---:|---:|---:|
| 99.0 | 4 | 4 | 0.000e+00 |
| 100.0 | 4 | 4 | 0.000e+00 |
| 101.0 | 4 | 4 | 0.000e+00 |

注意点与局限：

- 无极点形式避免 tan(gamma0 H) 极点误判为根；直接扫描正切残差会产生伪根。
- 本判定仅验证 transcendental relation 的数值求根，非海上实验验证；不覆盖衰减、非均匀地形和弹性底质。
- 能力台账缺口：TensorPhysics 仅有 thermo.heat.q4_steady_conduction 注册，无水声学条目。
- 生态摩擦：tools/kb_probe.py oss_solutions SQL 含未替换 %s 占位符。
- 回归测试：定向 eigenvalues/dispersion 测试 6 通过；完整水声模块 34 通过、3 失败（TL 单调性与射线/简正波交叉验证，发生在未修改基线，超出本单范围）。
- 运行环境：Python 3.11.6，NumPy 2.4.6，Matplotlib 3.10.8；模块路径 `/root/tp-agent/work/m33339/src/tensorphysics/domains/underwater_acoustic/pekeris.py`；基线提交 `a453a73af5ed2bb099a48de8574d1dc75ad8fbbf`；本次运行 0.91 s。

## 6. 误差判定（逐项，显式回答是否 < 3%）

| 量 | rel_error | 是否 <3% | 是否 <=0.5% |
|---|---:|---|---|
| mode1_horizontal_wavenumber | 0.000e+00 | 是 | 是 |
| mode2_horizontal_wavenumber | 0.000e+00 | 是 | 是 |
| mode3_horizontal_wavenumber | 0.000e+00 | 是 | 是 |
| mode4_horizontal_wavenumber | 0.000e+00 | 是 | 是 |

全部四个关键量均小于 3%，且均满足预声明 0.5% 容差。最终判定：**PASS**。

工件路径：`benchmarks/TP-PEKERIS-TRAPPED-MODES/case.json`、`run.py`、`results.json`、`verdict.json`、`audit.json`、`figures/pekeris_trapped_modes.png`。
