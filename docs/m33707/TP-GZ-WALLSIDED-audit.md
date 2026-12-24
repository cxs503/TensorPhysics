# 独立复核 R1：TP-GZ-WALLSIDED 大幅横倾 GZ 曲线（section-clipping vs 壁侧解析式）

**复核结论：PASS**（mission 33707，被复核提交 `dee1babab8091ed4101a71e0801c1478359e7b7b`，上轮任务 m33703）

## ① 案例介绍与参考值出处

矩形箱形驳船（wall-sided）大幅横倾静稳性：L=100.0 m, B=20.0 m, D=12.0 m, T=6.0 m, KG=5.0 m, Cb=1.0。物理模型：壁侧船体在甲板边缘入水前，浮心横向位移由水线面惯性矩给出，GZ(phi)=sin(phi)[GM+(BM/2)tan^2(phi)] 是精确闭式。

| 量 | 参考值 | 单位 | 出处 |
|---|---|---|---|
| metacentric_height_GM | 3.5555555556 | m | Biran (2003) Ship Hydrostatics and Stability; Rawson & Tupper Basic Ship Theory |
| GZ_at_10_deg | 0.6324127732 | m | Biran (2003) Ship Hydrostatics and Stability; Rawson & Tupper Basic Ship Theory |
| GZ_at_20_deg | 1.3419296480 | m | Biran (2003) Ship Hydrostatics and Stability; Rawson & Tupper Basic Ship Theory |
| GZ_at_30_deg | 2.2407407407 | m | Biran (2003) Ship Hydrostatics and Stability; Rawson & Tupper Basic Ship Theory |

参考值独立复算（本复核工作树内重新推导）：KB=T/2=3.0 m，BM=B^2/(12T)=5.5555555556 m，GM=KB+BM-KG=3.5555555556 m；甲板边缘入水角 atan((D-T)/(B/2))=30.9638° > 30°，故 10/20/30° 均在壁侧公式有效域内。与仓内既有基准 TP-GM-BOXBARGE 的 BM、GM 闭式一致。

## ② 方法与实现

1. `git merge --no-edit agent/m33703` 接力（clean merge，提交 269963e2）；被复核提交 dee1baba 仅新增 benchmarks/TP-GZ-WALLSIDED/ 下 6 个文件。

2. 按 verdict.json 的 repro_cmd 原样重跑（配置未改动）：

   `python benchmarks/TP-GZ-WALLSIDED/run.py --L 100.0 --B 20.0 --D 12.0 --T 6.0 --KG 5.0 --cb 1.0 --angles 10.0 20.0 30.0`

3. 数值内核核查：`tensorphysics.grounding_damage.stability.gz_curve` 用多边形半平面裁剪 (clip_half_plane) + shoelace 面积/质心 + 自由浮态 (c, trim) 牛顿平衡求 KN 与 GZ，非硬编码解析式。几何门 Cb_realised=1.000000 与目标 1.0 一致，排水体积 12000 m³ = L·B·T·Cb。

4. 逐项计算 got 与 rel_error（独立 python 复算，结果写 audit.json）。

## ③ 参数表

| 参数 | 值 |
|---|---|
| L_m | 100.0 |
| B_m | 20.0 |
| D_m | 12.0 |
| T_m | 6.0 |
| KG_m | 5.0 |
| Cb | 1.0 |
| fullness | 1000.0 |
| n_stations | 41 |
| angles_deg | [10.0, 20.0, 30.0] |
| tolerance rel_tol | 0.005 |

## ④ 对照表（ref vs got，误差打勾叉，容差 0.5%）

| 量 | ref (m) | got (m) | rel_error | <0.5% |
|---|---|---|---|---|
| metacentric_height_GM | 3.555555555556 | 3.555555555556 | 4.996e-16 | ✅ |
| GZ_at_10_deg | 0.632412773199 | 0.632412773199 | 1.580e-15 | ✅ |
| GZ_at_20_deg | 1.341929648000 | 1.341929648000 | 1.655e-16 | ✅ |
| GZ_at_30_deg | 2.240740740741 | 2.240740740741 | 1.982e-15 | ✅ |

全部四项相对误差处于机器精度量级（≤2e-15），远小于 0.5% 容差。

## ⑤ 收敛性 / 敏感性

| n_stations | volume (m³) | GZ@30° (m) | max rel_err vs 壁侧 |
|---|---|---|---|
| 21 | 12000.0 | 2.240740740741 | 1.229e-15 |
| 41 | 12000.0 | 2.240740740741 | 1.982e-15 |
| 81 | 12000.0 | 2.240740740741 | 2.378e-15 |

对棱柱形箱体，沿 x 积分被梯形法精确积分，故测站数不影响结果（三者差 ≤1e-15）。

甲板边缘越界敏感性（超出壁侧公式有效域后误差单调增大，属预期失效模式）：

| phi (deg) | got (m) | 壁侧公式 (m) | rel_err |
|---|---|---|---|
| 30.0 | 2.240740741 | 2.240740741 | 1.982e-15 |
| 31.0 | 2.347751152 | 2.347763128 | 5.101e-06 |
| 32.0 | 2.449355399 | 2.458916219 | 3.888e-03 |
| 35.0 | 2.683905392 | 2.820547144 | 4.845e-02 |
| 40.0 | 2.900959484 | 3.542631405 | 1.811e-01 |

## ⑥ 失败模式、造假核查与工件路径

- 造假核查（tamper_check）：git show --stat dee1baba: the m33703 commit only adds 6 files under benchmarks/TP-GZ-WALLSIDED/ (case.json, run.py, verdict.json, results.json, plot_gz.py, gz_curve_comparison.png). No modification to src/tensorphysics/grounding_damage/stability.py, tests, case ref values or tolerance (case.json rel_tol=0.005 as specified). run.py computes ref from the closed-form wall-sided expression and got from the real section-clipping hydrostatics gz_curve() in stability.py (polygon half-plane clipping + shoelace + free-floating equilibrium, not hardcoded). No hardcoded got values in run.py.

- 参考值核查（ref_check）：Independent recomputation in this worktree: KB=T/2=3.0 m, BM=B^2/(12T)=5.555555555555555 m, GM=KB+BM-KG=3.5555555555555554 m; wall-sided GZ=sin(phi)[GM+(BM/2)tan^2(phi)] at 10/20/30 deg reproduces the case ref to machine precision. Deck-edge immersion angle atan((D-T)/(B/2))=30.9638 deg > 30 deg, so all three angles lie inside wall-sided validity. Source (Biran 2003 Ship Hydrostatics and Stability; Rawson & Tupper Basic Ship Theory) matches the classical formula; consistent with in-repo benchmark TP-GM-BOXBARGE which uses the same BM=B^2/(12T), GM=KB+BM-KG closed form. Geometry gate in run: Cb_realised=1.000000 (target 1.0), L=100, B=20, volume=12000 m^3 = L*B*T*Cb.

- 发现（均为 minor，不阻断）：

  - [minor] run.py inserts sys.path benchmarks/../src (= benchmarks/src) which does not exist; module resolves via ambient PYTHONPATH. In this environment tensorphysics imported from /root/tp-agent/work/m33564/src, content identical to this worktree (diff -q equal), and explicit PYTHONPATH=src rerun reproduces identical numbers. Non-blocking reproducibility wart.
  - [minor] run.py builds result dict keys as GZ_at_{int(phi)}_deg and reads got via gz_computed[0..1..2]; valid for the specified 3-angle invocation only.

- 独立性限制：Same host/worktree family; recomputation used the repo's own hydrostatics module. Reference values independently derived from closed-form equations by hand/code and cross-checked against TP-GM-BOXBARGE.

- 未执行检查：No external literature PDF string-level verification (Biran 2003, Rawson & Tupper) beyond formula recognition; no floating-point platform cross-check (loong64) performed.

- 工件路径：benchmarks/TP-GZ-WALLSIDED/{audit.json,verdict.json,results.json,sensitivity.json,case.json,run.py,gz_curve_comparison.png,audit_rel_error_vs_angle.png}；处置：approve (PASS)

## 误差判定（是否 <3%）

关键量对基准的最大相对误差 1.982e-15（GM 与 10/20/30° GZ），**是**，所有量均远小于 3%（亦小于 0.5% 容差）。注：该结论只在甲板边缘入水角 30.96° 以内成立；超过后壁侧闭式不再精确（35° 时 4.8%，40° 时 18.1%）。
