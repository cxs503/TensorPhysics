# Tensor 系列工程对标抽查（2026-12-01）

本次以几何导入、多相流、结构极限载荷、流固耦合和颗粒计算吞吐为抽查对象。表中的商用或开源产品用于说明工程任务，数字来自链接所指版本的 Tensor 算例。商用软件同机、同网格的耗时与精度需要另行测量。

| 工程任务与参照产品 | Tensor 证据 | 下一次验收 |
|---|---|---|
| 船体几何导入与修复（Open CASCADE、Siemens NX） | 船型基准中 KCS 排水体积偏差 +0.30%，JBC 为 −18.28%，ONRT 有模型尺度疑点，KVLCC2 未生成足够水线。JBC 已通过封闭性检查，仍有明显体积误差。[TensorCAD 船型记录](https://github.com/cxs503/TensorCAD/blob/76f3cc8/benchmarks/verified/baseline_fleet/result.json) | 对每个输入冻结字节摘要、单位和吃水，记录修复前后表面数量。再核对水密性和排水体积，沿用该基准的 1% 容差。 |
| 气液界面输运（Fluent、OpenFOAM） | Hysing 腿在每直径 8、16 格上报告的速度随细化仍有明显变化。形状诊断使用了论文圆度的平方；本轮已更正圆度，另从交错网格面速度直接计算气相加权上升速度。[原网格审计](https://github.com/cxs503/TensorFVM/blob/0380c601/docs/GAP-FVM-TWOPHASE/HYSING-DECLARED-RESOLUTION.md) · [圆度修复](https://github.com/cxs503/TensorFVM/commit/771ea94e) · [速度观测量](https://github.com/cxs503/TensorFVM/commit/f22cd338) · [基准论文](https://doi.org/10.1002/fld.1934) | 对齐原始工况、边界、采样时刻及单位，分别核对速度峰值、质心和圆度曲线，再定位界面扩散与曲率误差。 |
| 弹塑性板的极限载荷和卸载残余挠度（Abaqus、Ansys Mechanical） | 板格三网格证据包曾在独立复核时无法由归档材料重建；首次屈服、塑性极限和永久挠度是三个独立观察量。[TensorFEM 证据包审计](https://github.com/cxs503/TensorFEM/blob/1bc4791/docs/AUDIT-GAP-PP-3-3GRID-BUNDLE.md) | 固定面内约束、载荷历史、材料和终止条件，保存三网格的原始载荷－挠度曲线，从曲线重算验收量。 |
| 弹性梁涡激振动（SPHinXsys、preCICE 耦合工作流） | Turek–Hron FSI2 的两个已归档长时工况中，梁尖响应与力系数均暂缓判定；细网格工况出现过阻尼。[TensorSPH 周期响应报告](https://github.com/cxs503/TensorSPH/blob/dc34ad5/docs/xval_fsi2/VIV_PERIODIC_VERDICT.md) | 固定无量纲参数，先取得稳定周期窗口，再用同一窗口比较梁尖幅值、频率、升阻力和界面功收支。 |
| 大颗粒数吞吐（Altair EDEM、LAMMPS） | 归档 CPU 运行含 103,823 个颗粒，每步 3.97 秒。该测试机无 CUDA，记录能支持 CPU 基线，GPU 吞吐仍需实测。[TensorDEM 吞吐记录](https://github.com/cxs503/TensorDEM/blob/b3932e53/benchmarks/gap_dem_gpu_100k/report.md) | 在声明型号的 GPU 上固定颗粒数、实际接触数和物理模型，报告预热后耗时、显存及相同输入的物理量差异。 |

抽查也有正向对照。TensorDG 的 Thacker 浅水算例在解析坡度与边界通量匹配时已报告二阶收敛；TensorBEM 已在 20,480 个面元的球面 Laplace 算例测量多层快速多极子矩阵向量乘。将这两项推广到通用边界、复杂几何或完整线性系统，需要分别给出相应工况的结果。[TensorDG 修复与复现](https://github.com/cxs503/TensorDG/blob/a5a2d68/docs/thacker_validation_fix.md) · [TensorBEM 计时范围与误差](https://github.com/cxs503/TensorBEM/blob/db724ee/docs/fmm_multilevel_scaling/README.md)

TensorLBM、TensorFVM、TensorSPH 和 TensorDEM 已在同一瞬态导热解析解上核对过逐截面传热量。上述优先级把这一验证方式推进到几何、非线性和耦合工况。平台、数据、知识、论文、工厂及应用层的生产部署成熟度需要单独审查。[四求解器导热验证](https://github.com/cxs503/TensorPhysics/blob/c2008b3/artifacts/verified_numerics_20261125/four_solver_insulated_wall_step.json)

对标资料可从以下公开入口交叉查阅：Open CASCADE 的 Shape Healing 手册描述导入后的几何修复范围；SPHinXsys 提供流固耦合示例；LAMMPS 的加速指南说明后端、硬件和问题规模对吞吐的影响。上表的误差与耗时均有独立的 Tensor 来源。[Open CASCADE Shape Healing](https://dev.opencascade.org/doc/overview/html/occt_user_guides__shape_healing.html) · [SPHinXsys](https://www.sphinxsys.org/) · [LAMMPS 加速指南](https://docs.lammps.org/Speed.html)


## 12 月 3 日按原始数据复核的开发顺序

下表保留 12 月 1 日抽查的五个工程问题，补充后续可复现的结果。误差只对应表中材料、网格、物理时间和观测量。各求解器的归档含原始数据和复算入口。

| 优先项 | 已有定量证据 | 下一项验收 |
|---|---|---|
| TensorFVM 气泡 | 已对齐 Hysing 两组论文材料与 SI 时钟。历史用例的无量纲终点 3 对应 2.142857 s。在 0.01–3 s 区间，三组公开上升速度曲线自身的合并 RMS 下限分别为 0.217 和 2.241 mm/s。工况 1 每直径 32 格时，算术与一格宽压力连线相对参考均值的 RMS 分别为 0.729 和 0.505 mm/s。 [工况时钟](https://github.com/cxs503/TensorFVM/blob/a1ad5a30cbe250ffc36ecfbc9f9309732055f833/docs/GAP-FVM-TWOPHASE/HYSING-DECLARED-RESOLUTION.md) · [13 条轨迹](https://github.com/cxs503/TensorFVM/blob/a1ad5a30cbe250ffc36ecfbc9f9309732055f833/docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/three_reference_trajectory_spread.json) · [常规单位误差](https://github.com/cxs503/TensorFVM/blob/a1ad5a30cbe250ffc36ecfbc9f9309732055f833/docs/GAP-FVM-TWOPHASE/HYSING-ELLIPSE-FACET-CURVATURE.md) | 在每直径 48 格复核工况 1 的速度、形心和完整轮廓，并分别报告工况 2 裙部的几何重叠与参考间分歧。常规气泡单位的全程场量门槛继续单独核对。 |
| TensorSPH 弹性梁流固耦合 | 已按 Re=100、固液密度比 10 和相似时间重新核对 FSI2。35–45 s 窗口的全格、半格固支处理均满足现有周期计分条件；横向半振幅分别为 60.329 和 64.236 mm，比 80.60 mm 参考值低 25.15% 和 20.30%。 [相似参数与参考](https://github.com/cxs503/TensorSPH/blob/0d8aa508dbfa2e3d4e92461f8f489638a69973ec/docs/xval_fsi2/FSI2_REFERENCE_CORRECTION.md) · [三个周期窗口](https://github.com/cxs503/TensorSPH/blob/0d8aa508dbfa2e3d4e92461f8f489638a69973ec/docs/xval_fsi2/CLAMP-QUADRATURE.md) | 在相同周期窗口比较分辨率、界面功和升阻力，定位剩余横向振幅偏低的来源。 |
| TensorFEM 弹塑性板 | 24×12 网格在 3、6、12 个卸载目标点下的永久挠度均为 2.565261 mm。64×32 网格的归档永久挠度为 2.629958 mm；该记录的极限载荷仍缺实测值。 [卸载步长对照](https://github.com/cxs503/TensorFEM/blob/0ff9a807ad21263c81dd980349267371a11d0f0c/docs/assets/gap_pp3_von_karman/unload-24x12-comparison.json) · [细网格原始记录](https://github.com/cxs503/TensorFEM/blob/0ff9a807ad21263c81dd980349267371a11d0f0c/docs/assets/gap_pp3_von_karman/plate-gauss-refined-64x32.json) | 保持相同面内约束和材料，独立验算首次屈服、峰值承载和卸载残余量；对未达到极限的曲线标明可判定范围。 |
| TensorCAD 商船排水量 | JBC 的来源尺度研究以两个独立长度估计约 1:39.73，半极差为 0.18%。该次粗网格重建的体积偏差为 −7.08%，仍超出 1% 目标。 [尺度采用与测量范围](https://github.com/cxs503/TensorCAD/blob/4d50a06cabb07e982f00ecff478cadf1f0064bac/docs/gap_cad_t1_jbc_scale_adoption.md) | 冻结同一批 IGES 字节、设计吃水和单位，对退化面片与封闭曲面分别做修复前后体积积分。 |
| TensorDEM 接触吞吐 | 已归档的 CPU 运行包含 103,823 个颗粒和 1,290,898 个配对，每步 3.9736 s；协议门槛为每步 2 s。 [协议及实测记录](https://github.com/cxs503/TensorDEM/blob/7f4087ee40e8d7eef5ff6aaa82a0db540a662257/benchmarks/gap_dem_gpu_100k/report.md) | 在注明型号的 GPU 上复用相同初态和接触模型，记录实测步时、显存及物理量差异。 |
