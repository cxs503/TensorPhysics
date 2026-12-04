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


### 48 格气泡与 3 MPa 钢板续算后的验收进展

| 问题 | 新的实测结果 | 下一项可核验的判断 |
|---|---|---|
| Hysing 工况 1 的上升速度 | 96 × 192 整槽、0.01–3 s，算术面密度配两种曲率对 TP2D 的速度 RMS 分别为 0.55952、0.55804 mm/s。保留最近线段曲率，改用一格宽压力条带，误差为 0.25869 mm/s。条带方案相对三组参考的合并 RMS 为 0.29484 mm/s，参考自身的 RMS 下限为 0.21662 mm/s。[曲率对照](https://github.com/cxs503/TensorFVM/blob/c3f57b992a4d9d3df595ab6707a72d10bedd4223/docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case1_full48_errors.json) · [三组速度误差分解](https://github.com/cxs503/TensorFVM/blob/610b2e7c7f34f362773f4d4a6430c43c1dcf9bfd/docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case1_pressure_link48_spread.json) | 将条带方案加密到每直径 64 格，复核速度、形心和三秒界面。 |
| Hysing 工况 2 的气泡裙部 | 48 × 192 半槽反射后，整泡和裙部对 TP2D 的几何交并比分别为 0.9702、0.1547。相对三组轮廓的平均裙部对称差为 33.949 cm²，其中参考分歧下限为 27.862 cm²，固定面积后仍有 3.753 cm² 的位置误差。[多边形面积分解](https://github.com/cxs503/TensorFVM/blob/49cdbf1b99635c76198b402a526ab4171932ebcd/docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/half_tank_polygon_consensus_48.json) | 在 24、32 格半槽上改变压力连线，对照速度误差和固定面积后的位置误差，再判断能否同时改善这两项。 |
| FSI2 周期流体力 | 35.08648 s 半格固支的升力峰值为 151.693，梁压力贡献 124.904。圆柱仿射压力算子修正后，短窗口内升力系数的最大变化为 0.000008。梁面 17 个等权采样点使单面均布压力合力偏高 6.25%，梯形端点修正已通过解析积分和 240 步起步复核。[梁面与圆柱压力分解](https://github.com/cxs503/TensorSPH/blob/41b9faabd11e8a8a5bcf59a5ad4a22c31bcfa2f7/docs/xval_fsi2/CYLINDER_BODY_FORCE.md) | 比较两种梁面权重在 35–45 s 相同窗口的梁尖幅值与升阻力。 |
| DH36 钢板加载上限 | 16×8 网格将压力从 1.923788169 MPa 分八个新增目标加到 3 MPa，卸载至零后残余挠度为 9.73190 mm。末段增量刚度为初始刚度的 3.207 倍。该压力路径仍未测得极限载荷。[两网格与两种压力步长](https://github.com/cxs503/TensorFEM/blob/faf0d285c3c8eb232dcf9790bb0159059e3b37de/docs/assets/gap_pp3_von_karman/plate-3mpa-comparison.json) | 以更细网格复核 3 MPa 的残余挠度和末段刚度，保留相同的面内约束和材料硬化。 |


### 按相同时间窗复核气泡速度和流固耦合响应

- **Hysing 工况 2。** 在每直径 48 格、2.25–3 s 的同一窗口，求解器气相平均速度比 TP2D 高 1.626 mm/s；按质心位移求平均速度则高 4.976 mm/s。下一次对比压力连线时固定物理窗口，同时报告两种速度、三组参考及裙部几何误差。[十条轨迹的窗口数据](https://github.com/cxs503/TensorFVM/blob/e4c1fbb816d7358fe672d06f111888f2e06ab970/docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/late_velocity_windows.json) · [中文复算教程](https://github.com/cxs503/TensorAcademy/blob/840aab0f37c8f7a6faad4227394ac7da3b7964fd/docs/HYSING-LATE-WINDOW-SPEED.md)
- **FSI2 反射出口。** 相同入口和固支下，粒距 20 mm 与 10 mm 在 15–25 s 的梁尖横向半振幅分别为 78.196 和 186.031 mm，两组均未通过周期判定。细网格梁面在 11.20704 s 首次穿过顶壁，梁尖中心线在 15.22144 s 穿过底壁。两组粒子收支逐步闭合。下一项保持 10 mm 粒距和入口条件，单独改变梁根固支处理，对照首次越壁区间、周期判定和梁尖时序。[两张网格的原始窗口与判定](https://github.com/cxs503/TensorSPH/blob/6cd0712418f5d584d394af1e51152e4e04893476/docs/xval_fsi2/assets/reflected-spacing-25s.json) · [中文复算教程](https://github.com/cxs503/TensorAcademy/blob/840aab0f37c8f7a6faad4227394ac7da3b7964fd/docs/FSI2-REFLECTED-SPACING.md)

### Hysing 整槽加密与 DH36 钢板卸载终点

| 工况与观测量 | 本轮实测 | 下一项验收 |
|---|---|---|
| Hysing 工况 1，整槽气泡上升速度 | 单格宽压力采样带，128 × 256 网格，5,029 步到达 3 s。TP2D、FreeLIFE、MooNMD 三组参考的速度均方根误差分别为 0.149、0.483、0.140 mm/s。从每直径 48 格加密到 64 格，汇总误差从 0.295 变为 0.303 mm/s，参考组间均方根离散度为 0.217 mm/s。 | 已完成每直径 8、16、32、48、64 格的配对。64 格时，算术面密度与单格条带相对三组参考均值的速度 RMS 为 0.35234 和 0.21185 mm/s；条带在 48 格时为 0.20001 mm/s。保留逐组误差和轮廓，后续改变界面输运时沿用这五组基线。[五网格归档](https://github.com/cxs503/TensorFVM/blob/2d0c00651cc8b1697787c145f485d24a1e14cfb8/docs/GAP-FVM-TWOPHASE/HYSING-PRESSURE-AMG.md) · [五网格复算课](https://github.com/cxs503/TensorAcademy/blob/df8db42dc2cb17c19f7195bca0a7f6c97147a98e/docs/HYSING-MATCHED-PRESSURE-64.md)。[归档与复现](https://github.com/cxs503/TensorFVM/blob/c37f1ff08fc0d7316467f8c6bd9abff7371c2d32/docs/GAP-FVM-TWOPHASE/HYSING-PRESSURE-AMG.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/52ae98f6ccba6f876501025bc1ae2571029f3e49/docs/HYSING-FINITE-LINK-64.md) |
| Hysing 工况 2，气泡初始边缘加速度 | 即使直接采用圆盘与压力采样带的精确交叠面积，每直径 64 格时，带宽从零增到一格，边缘加速度 RMS 误差仍从 0.179 升到 0.316 m/s²。 | 压力面几何精度与速度预测分别验收，并核对有限时间内的气泡裙部形状。[独立参考与复现](https://github.com/cxs503/TensorFVM/blob/dee9c18972ba12688eb8331ac28bd0978c4b239e/docs/GAP-FVM-TWOPHASE/HYSING-DISK-PRESSURE-STRIPS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/57831004dd4773104aef02f749fbb4ae5e9bcb99/docs/HYSING-DISK-PRESSURE-STRIPS.md) |
| DH36 钢板，3 MPa 加载和零载永久挠度 | 24 × 12 网格达到 3 MPa，首次屈服压力与同网格独立弹性根相差 0.467 Pa。原卸载路径只达到 32.425 Pa，在该点的 9.88163 mm 含剩余压力的贡献。 | 要求从初始无载状态重复完整路径、达到实际零压力且保持原先对未约束自由度的残差判据，再分别检验载荷步长和网格敏感性。[原始路径与终点核验](https://github.com/cxs503/TensorFEM/blob/dbd78c2bafc1288177397d0c0dfff3c77d41ad63/docs/DH36-3MPA-PARTIAL-UNLOAD.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/b94bc9e263273d4d8a333269d4c6abcb2a5a532e/docs/DH36-3MPA-PARTIAL-UNLOAD.md) |

**DH36 零载终点复验。** 用相对于单元首节点的横向位移计算剪切应变，两次独立完整加载和卸载都复现了全部 16 个已归档加载点，满足原零载残差判据，中心永久挠度为 9.88109174 mm。24×12 网格的零载终点已验收；压力增量和网格收敛仍需分别对照。独立弹性根只校核首次屈服。[零载终点数据](https://github.com/cxs503/TensorFEM/blob/49517a817042d2c63ba53caa7b0c3f9423fdc554/docs/assets/gap_pp3_von_karman/plate-3mpa-24x12-relative-shear-endpoint.json) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/447994a9f9a389982c85a8b2554dddbe8ad13136/docs/DH36-3MPA-ZERO-EQUILIBRIUM.md)

### 气泡单位误差的算子对照与钢板加载增量

- Hysing 工况 1 在两张网格、三组单位下分别运行到 3 s。把 SI 曲率传给换算单位解后，0/6 组通过原阈值；只共享相动量输运速度增量时 6/6 组通过；同时共享两者时 6/6 组通过。优先核查独立相动量输运中的拟合与通量限制，再用独立运行验收。共享另一条轨迹所得的通过率只适合定位误差。[全部对照与三组独立参考](https://github.com/cxs503/TensorFVM/blob/c3a7b9002630c95709d8ce0c611127b563cbbb04/docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/unit_operator_controls.json) · [中文复算](https://github.com/cxs503/TensorAcademy/blob/7ae9dd684a1bc6de25c9a04759d0617de2d654e7/docs/HYSING-UNIT-OPERATOR-CONTROLS.md)
- 可选的相对动量公式在 16 组均速分层试验中均返回精确零增量，剪切接触的周期面速度最大误差为 2.22×10⁻¹³ m/s。工况 1 的独立三秒换算中 0/6 组通过；后续以解析接触、物理上升速度和单位换算误差共同检验相速度拟合。[局部输运及整槽验证](https://github.com/cxs503/TensorFVM/blob/0d2d686724b683d073be9fc09754d06122979fb7/docs/GAP-FVM-TWOPHASE/HYSING-RELATIVE-MATERIAL-MOMENTUM.md) · [中文复算](https://github.com/cxs503/TensorAcademy/blob/99d2c14a3c1ac4a3b369210af2d61e5d83089619/docs/HYSING-RELATIVE-MATERIAL-MOMENTUM.md)
- DH36 钢板 24×12 网格的最后四个加载区间减半后，零载永久挠度从 9.88109 变为 9.87451 mm。共同加载压力处的最大挠度差为 0.00272 mm。下一次网格加密保留两套压力阶梯和零载判定。[钢板数据与复现](https://github.com/cxs503/TensorFEM/blob/ff553b1e04b93e71f2dfefc73f6046c85eb3b864/docs/DH36-3MPA-ZERO-EQUILIBRIUM.md) · [中文复算](https://github.com/cxs503/TensorAcademy/blob/91a3a4de24d65084cd60564411bfd29fd4018b4b/docs/DH36-3MPA-ZERO-EQUILIBRIUM.md)

### KCS 排水体积与 FSI2 振幅的独立参考

| 工况与观测窗口 | 参考及测量 | 验收范围 |
|---|---|---|
| KCS 满尺度船体，吃水 10.8 m | NMRI 与 SIMMAN 的归档参考均为 52,030 m³。对同一组 55 张 IGES 曲面做四种重建，独立积分导出的 STL，体积相对误差依次为 +0.71746%、−0.14205%、−0.08844%、+0.35395%。 | 四组均达到 1% 排水体积阈值。固定网格与水线点数后，将曲面采样密度加倍引起 230.17 m³ 变化，下一步应单独量化曲面采样误差。 |
| FSI2 反射出口、整格固支，25–35 s | 粒距从 20 mm 减为 10 mm，横向梁尖半振幅由 59.1543 变为 190.6193 mm，平均阻力系数由 3.76800 变为 −1.31926。 | 两组均暂缓周期评分。后续加密须核查启动阶段的壁面运动和粒子收支，再与周期参考比较。 |
| FSI2 反射出口、半格固支、粒距 20 mm，35–45 s | 等权和梯形梁面压力积分的横向梁尖半振幅分别为 64.23589 和 44.59343 mm，相对 80.60 mm 独立参考分别低 20.30% 和 44.67%。 | 两组均可周期评分，均超出 15% 振幅容差。等权积分在此工况下更接近参考。继续检验粒距对同一固支条件的影响。 |

- [KCS 四组重建与复现](https://github.com/cxs503/TensorCAD/blob/161fbf9437b187ea3c67c1a919b5b4a9a132da09/docs/benchmarks/kcs-displacement/README.md) · [KCS 中文教程](https://github.com/cxs503/TensorAcademy/blob/8b9a81578888ff897d3a95f5dfb0442cf8e8eac7/docs/KCS-IGES-DISPLACEMENT.md)
- [FSI2 整格固支加密](https://github.com/cxs503/TensorSPH/blob/f2032e46f18bc7d542b2b64e7e75b767ea3f6363/docs/xval_fsi2/REFLECTED-SPACING.md) · [粒距对照教程](https://github.com/cxs503/TensorAcademy/blob/7ff92445ce649a8714965a69630f116cd6a85967/docs/FSI2-REFLECTED-SPACING.md)
- [FSI2 半格固支积分对照](https://github.com/cxs503/TensorSPH/blob/4fdb27512e641d417219a0ff3e377789c9c226f6/docs/xval_fsi2/TRACTION-WINDOW.md) · [梁面载荷积分教程](https://github.com/cxs503/TensorAcademy/blob/70790277c10bcb0d3983d24ba1c673533da806a8/docs/FSI2-TRACTION-WINDOW.md)

### 密度单位、输运动量与船体表面测量

- Hysing 工况 2 在密度单位换算、3 s 整段、每直径 8 格时，改用相对动量后最大相分数差从 1.1061×10⁻⁸ 降为 4.5269×10⁻⁹，通过全部单位判据。16 格时原形式通过，相对动量形式的相分数差为 1.5309×10⁻⁸，超过 10⁻⁸。两张网格相对 TP2D 的物理终速分别低约 16.79 和 6.29 mm/s。增加 12 格与 24 格对照以检验分辨率敏感性。[求解器归档](https://github.com/cxs503/TensorFVM/blob/056661aff8da68443fa1d37ff7d546391b8e82f2/docs/GAP-FVM-TWOPHASE/HYSING-CASE2-DENSITY-FIT.md) · [中文复算](https://github.com/cxs503/TensorAcademy/blob/98fa8b5dd71067d9b35978a94cc9c0e46732031b/docs/HYSING-CASE2-DENSITY-FIT.md)
- 用密度比 1000 的平移矩形独立检验相动量输运。在混合面保留输运后的两相速度差，线性标量在 24² 和 48² 网格上的最大相对动量 L1 误差分别由 7.539% 和 2.973% 降到 5.507% 和 1.698%。此处的接触面运动由解析解指定。[求解器归档](https://github.com/cxs503/TensorFVM/blob/17f70d98476f445c2675b3ea728926119ce6a3ba/docs/GAP-FVM-TWOPHASE/ADVECTED-MATERIAL-SLIP.md) · [中文复算](https://github.com/cxs503/TensorAcademy/blob/d8a8d45c840d77398a769854319fafe269caccf7/docs/MOVING-MATERIAL-SLIP.md)
- 箱形船体的湿表面积解析值为 20 m²，先前计入水线顶盖后多报 8 m²。修正后七组网格的最大绝对误差为 7.11×10⁻¹⁵ m²。[求解器归档](https://github.com/cxs503/TensorCAD/blob/8266528f4db795337a8c4ce7dc09cce3da71f611/docs/benchmarks/transom/README.md) · [中文复算](https://github.com/cxs503/TensorAcademy/blob/06956787413249de6eaeabe2beac8ce97ca81757/docs/CAD-IGES-TRANSOM.md)
- 同一 KCS 船体，四组封闭网格全部通过 1% 体积容差。湿表面积相对 Tokyo 2015 的 9,424 m² 高出 3.52% 至 122.52%，相对 SIMMAN 2008 的 9,530 m² 高出 2.37% 至 120.05%。固定网格和水线点数后须检查原曲面采样密度，体积一项不足以验收阻力计算所需的几何量。[求解器归档](https://github.com/cxs503/TensorCAD/blob/aa2e7090092ebb8a58f761ee3a8f5887cecc3eae/docs/benchmarks/kcs-displacement/README.md) · [中文复算](https://github.com/cxs503/TensorAcademy/blob/7f31f884e4ba818a1bbeb18b5d1422319c7094d4/docs/KCS-IGES-DISPLACEMENT.md)
- KCS 原始半船曲面按 33² 点采样时越过中线 0.09317 mm，依赖坐标范围自动分类只得到 0.139 m³ 排水体积。使用已知半船约定后，同一组曲面给出 51,896.979 m³，比 52,030 m³ 低 0.256%，型宽误差为 +0.0228%。下一步复查该约定、原始曲面采样与封闭网格重建的各自影响。[求解器归档](https://github.com/cxs503/TensorCAD/blob/17d78220653cae6fc907de95c021fe5cb501775c/docs/benchmarks/kcs-displacement/MODEL-SYMMETRY.md) · [中文复算](https://github.com/cxs503/TensorAcademy/blob/62c189af2d8ac364eafc9b8bf66b4fd1d01d0629/docs/KCS-MODEL-SYMMETRY.md)

### 三秒气泡的轨迹、反射误差与 KCS 原始湿面

| 工程观测 | 本次实测 | 下一步验收 |
|---|---|---|
| Hysing 工况 2，16 格/直径，半槽反射 | 在相同的整格压力带宽下，把压力通路从串联改为并联，三秒终态裙部面积对称差从 62.52 降到 35.05 cm²；上升速度相对三组参考均值的整段 RMS 从 4.09 增到 11.48 mm/s。 | 保留速度与裙部面积两项，在更细网格独立检查，先验证并联通路与相动量输运的配合。[求解器记录](https://github.com/cxs503/TensorFVM/blob/349398e450a887f9578b910dc1e2554f94c03181/docs/GAP-FVM-TWOPHASE/HYSING-PARALLEL-PRESSURE-EVOLUTION.md) · [中文案例](https://github.com/cxs503/TensorAcademy/blob/a40457981f8fbb8827724993cd8ea2cab15c3100/docs/HYSING-PARALLEL-PRESSURE-EVOLUTION.md) |
| 同一工况，整槽密度单位换算 | 16 格并联方案最大相分数差达 1。三秒内相分数误差均方积分的 53.22% 来自破坏左右反射对称性的部分；其余部分满足反射对称性。 | 逐步恢复已复算。在每直径 16 格的 3,118 个 SI 步上，恢复后单步最大速度差为 4.69×10⁻¹² m/s，自由推进最大速度差为 2.0485 m/s。继续用独立推进检验 8、16 格的原单位门槛，并以物理参考核对压力修正的影响。[逐步恢复归档](https://github.com/cxs503/TensorFVM/blob/6e4506f5cabe00bf72f02a38158f195935e58136/docs/GAP-FVM-TWOPHASE/HYSING-SINGLE-STEP-UNIT-DEFECT.md) · [单位误差复算课](https://github.com/cxs503/TensorAcademy/blob/1cc8dac13dfd93fc3ad2ae2f8f80c9b905b97ef6/docs/HYSING-PARALLEL-PRESSURE-PATHS.md)。[求解器记录](https://github.com/cxs503/TensorFVM/blob/02864556b5fafd94e563cdaef271c54323631cb2/docs/GAP-FVM-TWOPHASE/HYSING-DENSITY-ERROR-SYMMETRY.md) · [中文案例](https://github.com/cxs503/TensorAcademy/blob/01e87c0e04a39c68c4e5f901db28860cbdf60f9d/docs/HYSING-DENSITY-ERROR-SYMMETRY.md) |
| KCS 半船、10.8 m 吃水，船壳去重 | 100 × 0.01 m 面板原本误删一半，修正后保留解析面积 1 m²。KCS 每方向 33 点时，修正后的全船湿表面积为 9,541.453 m²，相对 9,424 和 9,530 m² 分别为 +1.25% 和 +0.12%。 | 后续船体参考比较须注明吃水、几何路线与面积口径，独立考核排水体积和湿表面积。[求解器记录](https://github.com/cxs503/TensorCAD/blob/41d78661c44794a2769e57a4b9b0c4cd71eb5ac8/docs/benchmarks/kcs-displacement/SURFACE-REFINEMENT.md) · [中文案例](https://github.com/cxs503/TensorAcademy/blob/05629ef5bd5179ded8ffd3fe12289898c560cb44/docs/KCS-SURFACE-REFINEMENT.md) |

### 从平面压力传递到密闭槽投影

| 工况 | 实测结果 | 下一次验收 |
|---|---|---|
| 固定斜界面，给定外圈压力 | 在两种密度比、五个角度和三张网格上完成 180 次全局压力求解。每边 64 格时，三次制造解的最坏面加速度 RMS 误差为一次重建 0.10631 m/s²、二次重建 8.302×10⁻⁶ m/s²。 | 保留独立面平均与局部守恒检查，将界面重建推广到曲面。[求解器归档](https://github.com/cxs503/TensorFVM/blob/3d530833f98dfb3781146fb171df7f43f9123b94/docs/GAP-FVM-TWOPHASE/PLANAR-PRESSURE-SOLVE.md) · [中文复算](https://github.com/cxs503/TensorAcademy/blob/f6725b6ebae518f962ebf8cff97478a1738f26ce/docs/PLANAR-PRESSURE-SOLVE.md) |
| 固定斜界面，密闭槽速度投影 | 在涡旋上叠加独立积分的压力扰动；60 次投影中的最大校正后散度为 8.51×10⁻¹² s⁻¹。64 格二次重建的最坏涡旋速度 RMS 为 1.412×10⁻⁴ m/s。 | 在原始 Hysing 槽上改为圆形气泡，用有限槽内外势流单独核验初始界面加速度。[求解器归档](https://github.com/cxs503/TensorFVM/blob/d926478d7cd0e3e4cb6ce740ed8603bb6b81b074/docs/GAP-FVM-TWOPHASE/SEALED-PLANAR-PROJECTION.md) · [中文复算](https://github.com/cxs503/TensorAcademy/blob/71455246bf7f5e5b3b393ea5f392b2a5ed4013bf/docs/SEALED-PLANAR-PROJECTION.md) |
| Hysing 工况 2，16 格/直径，三秒 | 并联压力通路设置单步动能上限 1.25 后，半槽上升速度 RMS 从 11.4761 降到 5.4553 mm/s；裙部面积差从 35.05 增到 64.34 cm²。整槽独立换算的最大速度差从 2.0485 降到 0.005640 m/s，仍未通过原单位门槛。 | 保留单位、速度和裙部三项判据，分别复核初始圆形界面和随后变形界面的响应。[求解器归档](https://github.com/cxs503/TensorFVM/blob/859adfd2881bd69105d9e445cdc0caa9a1192ecf/docs/GAP-FVM-TWOPHASE/HYSING-PRESSURE-LINK-ENERGY-BOUND.md) · [中文复算](https://github.com/cxs503/TensorAcademy/blob/92d95db50ece2830c3dcbb1696c99f19aed894a5/docs/HYSING-PRESSURE-LINK-ENERGY-BOUND.md) |

### 从初始圆泡到体积分数重建的 Hysing 压力验证

- 在已知圆形界面的密闭槽中，工况 2 每直径 64 格，首步重力脉冲的切向加速度跳量 RMS 误差由并联压力通路的 0.17649 降到 0.008277 m/s²。给定曲率时，工况 1 与工况 2 的圆泡毛细平衡分别得到 98 Pa 和 7.84 Pa，静止速度均为零。[工况与回归](https://github.com/cxs503/TensorFVM/blob/6537017c8fef71272481387ebeaa12a24ddbe350/docs/GAP-FVM-TWOPHASE/HYSING-CIRCULAR-PRESSURE-TRANSMISSION.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/4c250593cca23855f01e474b0673c9c96eae9544/docs/HYSING-CIRCULAR-PRESSURE-TRANSMISSION.md) · [工况与回归](https://github.com/cxs503/TensorFVM/blob/33127d5373e8dd11e4787bc6061402e4e846a6d6/docs/GAP-FVM-TWOPHASE/CIRCULAR-LAPLACE-BALANCE.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/c8c47ba9ff3c0151d8f2e0c75d931e3958b0024b/docs/CIRCULAR-LAPLACE-BALANCE.md)
- 由液相体积分数重建界面后，用三种轴长组合、两种密度比及三张网格复核制造解。每直径 64 格的工况 2 首步，气泡内核加速度 RMS 误差为 0.0004661 m/s²，给定精确圆时为 0.00001309 m/s²。下一项逐步用运动气泡体积分数更新界面，同时核对散度及单位变换。[工况与回归](https://github.com/cxs503/TensorFVM/blob/0ac84d6b42045912ae921af994cefaa9181d023d/docs/GAP-FVM-TWOPHASE/PLIC-PRESSURE-TRANSMISSION.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/776a4ddbe6f2d398735e7feb14e22ff549fc3ef9/docs/PLIC-PRESSURE-TRANSMISSION.md)
- 三秒原工况的独立基线保留四张网格和三组参考。每直径 24 格时，两种动量计算的液相分数换算差峰值分别为 1.48×10⁻⁶ 与 1.61×10⁻⁶，均超出现有门槛。运动界面算例仍须验收完整时段的单位、裙部轮廓和上升速度。[工况与回归](https://github.com/cxs503/TensorFVM/blob/4a093aea9b2d44b3bdf3b1a7b08f21b38d01666d/docs/GAP-FVM-TWOPHASE/HYSING-CASE2-DENSITY-RESOLUTION.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/8c391063010c299251d7fee5fb48adc033757abe/docs/HYSING-CASE2-DENSITY-RESOLUTION.md)

### 运动气泡的压力、动能与裙部误差

- 在两张网格、两个早期时窗上重复三种压力方案。每直径 16 格的界面总压算例在 0.253 s 首次超过稳定步换算容差，0.298 s 首次超过相分数容差。用液相密度归一化后，0.5 s 的相分数峰值差从 6.36×10⁻⁸ 降到 4.10×10⁻⁸，仍高于 10⁻⁸。[工况与复现](https://github.com/cxs503/TensorFVM/blob/ae745944657031b8aff0669811dfe32a91e43afe/docs/GAP-FVM-TWOPHASE/HYSING-MOVING-PLIC-PRESSURE.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/b711b36d7d15935f4fff85b3deaf675626d21f8e/docs/HYSING-MOVING-PLIC-PRESSURE.md)
- 在每直径 8 格的 1.995321 s 预测面场上，二次界面压力投影满足散度约束，但将动能放大为 29.58 倍。加入面质量动能约束后，最大面速度为 0.66449 m/s；与独立流函数复算的速度误差为 3.44×10⁻¹⁴ m/s。[工况与复现](https://github.com/cxs503/TensorFVM/blob/06efd86bb0e14840214a3f7917f765a3bc3a435f/docs/GAP-FVM-TWOPHASE/HYSING-PRESSURE-ENERGY-STEP.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/ce346c8cdd93f907c090075f6651e96d5fc26f48/docs/HYSING-PRESSURE-ENERGY-STEP.md)
- 同网格整槽的三秒 SI 轨迹，相对 TP2D 的上升速度 RMS 从 23.44 降到 6.99 mm/s，裙部面积对称差从 257.49 降到 25.68 cm²。受限投影的独立密度单位验收仍失败。下一项在每直径 16 格重算这些量，同时定位单位换算差异首次增长的时间步。[工况与复现](https://github.com/cxs503/TensorFVM/blob/9b7f7d0a53c41c27e3398c76e7d88a7e57d613c1/docs/GAP-FVM-TWOPHASE/HYSING-BOUNDED-PRESSURE-SKIRT-8.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/4a9c2c65b31dad2db28055ffcec0500efc706ff3/docs/HYSING-BOUNDED-PRESSURE-SKIRT-8.md)

### 两张整槽网格的单位检查与 RT0 两相压力验证

- 在每直径 16 格、三秒整槽工况中，动能受限投影把 TP2D 裙部面积差从 45.86 降至 22.05 cm²，三组参考的裙部面积差均下降。TP2D 的速度 RMS 从 5.78 降至 4.52 mm/s，FreeLIFE 则从 4.92 升至 8.11 mm/s。密度单位换算的最大速度差为 0.31102 m/s。[求解器归档](https://github.com/cxs503/TensorFVM/blob/9fd7f69e3d4c64827775e6deeb1f77e8f8e97ef2/docs/GAP-FVM-TWOPHASE/HYSING-BOUNDED-PRESSURE-TWO-GRIDS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/a851ed3dc1ff1b618e5aaa0e09350404db45e17b/docs/HYSING-BOUNDED-PRESSURE-TWO-GRIDS.md)
- RT0 按气液占比和面积矩积分动能，十二组水平分层静压和混合方程对照中，静止速度均为零。对每个原单元采用 2 × 2 压力子格后，每直径 64 格高密度比圆泡的首步边缘加速度 RMS 从 0.31644 降至 0.19140 m/s²，切向跳量误差从 0.13329 降至 0.02613 m/s²。[求解器归档](https://github.com/cxs503/TensorFVM/blob/b86c49be708a59d79c35fe8ac827b44f4cb17786/docs/GAP-FVM-TWOPHASE/HYSING-RT0-PHASE-MASS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/c677fa0bb3a1528edbfdff2f5addf36d59a7dad1/docs/HYSING-RT0-PHASE-MASS.md) · [求解器归档](https://github.com/cxs503/TensorFVM/blob/8e26bec9b13abb1ed3856135d438f698571dbbea/docs/GAP-FVM-TWOPHASE/HYSING-RT0-PRESSURE-SUBCELLS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/712e0db7ad209d5b99982c2f0d680bd14a3072e8/docs/HYSING-RT0-PRESSURE-SUBCELLS.md)
- 静止圆泡采用相同的高度抛物线估计曲率时，在工况二每直径 32 格的父网格压力上，按面力做功将寄生速度从 6.30×10⁻⁵ 降至 3.01×10⁻⁶ m/s。给定精确圆曲率时恢复 7.84 Pa 静压差。下一项在完整三秒工况上交叉比较压力网格与毛细面力、速度与裙部，再以同样的峰值门槛复核单位一致性。[求解器归档](https://github.com/cxs503/TensorFVM/blob/897c747de299062ee6a8d871a57b3ac4aaf88214/docs/GAP-FVM-TWOPHASE/HYSING-RT0-CAPILLARY-WORK.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/1c051c20e5e7ead29b23069080760f80fdd8f51b/docs/HYSING-RT0-CAPILLARY-WORK.md)

### 两相黏性应力与压力的耦合验证

TensorFVM 将黏性应力和 RT0 压力放在同一个隐式系统中。以自由滑移方槽的解析衰减涡为参考，每边 8、16、32 格的空间衰减率误差依次为 0.02550、0.00635、0.00159 s⁻¹。32 格时，将到 0.4 s 的时间步数从 8 增至 16，振幅时间误差从 0.01693 降至 0.00865。另用十二个分层材料算例对照独立组装的速度压力混合方程，最大速度差为 6.22×10⁻¹⁵ m/s，最大压力差为 1.87×10⁻¹¹ Pa。移动气泡的裙部、速度及密度单位误差仍单独验收。[求解器归档](https://github.com/cxs503/TensorFVM/blob/b5bf9876d3313c4945c8b04ad4f104541a13d225/docs/GAP-FVM-TWOPHASE/RT0-IMPLICIT-STOKES.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/951cf3c119c025cbb37ac648690139342bdd381b/docs/RT0-IMPLICIT-STOKES.md)

### 界面压力跳跃、独立选步与三秒裙部复核

- 在有限深度双层流体中，指定正弦界面曲率并测量初始恢复加速度。液气密度比 1000 时，每边 16、32、64 格的父网格加速度相对误差分别为 1.1872%、0.2948%、0.0736%。另以斜线独立积分检验界面压力做功，差值为 1.08×10⁻¹⁶ W/m。[求解器归档](https://github.com/cxs503/TensorFVM/blob/e264adcc476f945fae1c0a54e58901410285b0e8/docs/GAP-FVM-TWOPHASE/RT0-INTERFACE-PRESSURE-JUMP.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/1301fa7e056383945fe2d883ab30e12116ab2107/docs/RT0-INTERFACE-PRESSURE-JUMP.md)
- 在每直径 8 格的 Hysing 工况二上，按液体密度组装应力、输运及选步系数。密度单位为 1000 与 997 kg/m³ 时，独立选步给出相同的三秒时钟、体积分数和速度。换为 999 kg/m³ 后，独立时钟的末态体积分数差为 3.091e-09，另一次共享步长试验的全程体积分数峰值为 1.669e-08。相对 TP2D 的物理速度 RMS 为 15.940 mm/s，裙部面积差为 164.08 cm²。[求解器归档](https://github.com/cxs503/TensorFVM/blob/8d07312a149ee06405e5a2cfad8260eee7018f0f/docs/GAP-FVM-TWOPHASE/HYSING-RT0-DENSITY-UNIT-CLOCKS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/e18baa55ee1c10b350af9aed6a64d9d09a5810bc/docs/HYSING-RT0-DENSITY-UNIT-CLOCKS.md)

### 用独立速度史和裙部轮廓检验压力网格与施力方式

- 两张母网格和四种压力、毛细面力组合各自从静止复跑到三秒。在每直径 16 格、压力每轴二分、采用速度增量时，相对 TP2D 的速度 RMS 为 3.077 mm/s，裙部面积差为 23.83 cm²；同一组合的密度换算速度峰值差为 0.015825 m/s。0/8 个组合通过全程单位门槛。[求解器归档](https://github.com/cxs503/TensorFVM/blob/e37ccf72ef5f7e5a90252b910abf8207aca65693/docs/GAP-FVM-TWOPHASE/HYSING-RT0-THREE-SECOND-TRAJECTORIES.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/e402df40b82f79093a4eb2aeb5cdbec728ec1f30/docs/HYSING-RT0-THREE-SECOND-TRAJECTORIES.md)
- 在每直径 16 格的黏性压力耦合工况中，将毛细面力换为顶点曲率产生的界面压力跳跃后，相对三组速度均值的 RMS 从 4.796 降至 4.693 mm/s，参考组之间的 RMS 为 2.241 mm/s。固定各自裙部面积后，剩余的位置误差从 21.687 增至 25.733 cm²。[求解器归档](https://github.com/cxs503/TensorFVM/blob/cfb4c2b6827ebd40cf4ae0f55a451dfac8e157c4/docs/GAP-FVM-TWOPHASE/HYSING-RECONSTRUCTED-JUMP.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/eca9faa456cd784abddca3d89a9fdf65bdcf1d0b/docs/HYSING-RECONSTRUCTED-JUMP.md)

### 裙部几何覆盖率和自然单位下的求解器复算

- 十二条已复跑的整槽轨迹与三个三秒参考轮廓逐组比较。每直径 16 格时，压力子格配速度增量的 TP2D 裙部面积对称差为 23.83 cm²，参考覆盖率近零。父网格毛细面力做功的面积差为 22.33 cm²，参考覆盖率为 78.51%。[求解器归档](https://github.com/cxs503/TensorFVM/blob/e04531aa04b9c7726ad0d5afa84c1f355891dfd9/docs/GAP-FVM-TWOPHASE/HYSING-SKIRT-COVERAGE.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/37accd9d1b64f6edd022ed43d0a3ebb5d7560f40/docs/HYSING-SKIRT-COVERAGE.md)
- 已可从安装包直接运行耦合 RT0 求解器。每直径 8 格时，在密度单位 1000 kg/m³ 下，四组长度与速度单位中 4 组通过共享步长全程门槛。取直径 0.5 m 和重力速度 0.7 m/s 为单位后，独立选步到三秒时的速度差为 2.2263e-09 m/s。[求解器归档](https://github.com/cxs503/TensorFVM/blob/e80396bb61b9bf3c89ae1ef95b7aef4e1bbabca6/docs/GAP-FVM-TWOPHASE/HYSING-LENGTH-VELOCITY-UNITS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/cb20e61117e90adae0d6dd1ef93b943135fc916b/docs/HYSING-LENGTH-VELOCITY-UNITS.md)

### Hysing 工况二加密到每直径 24 格后的验收缺口

从 13 种格式中按 16 格的整段速度 RMS 和末态裙部覆盖率分别选出两种，再固定离散和选步器，从静止加密到 24 格。对照 TP2D、FreeLIFE、MooNMD 的 0.01 至 3 s 速度曲线和 3 s 原始轮廓。每种 24 格轨迹独立运行两次，时间史逐字节一致。[选型依据](https://github.com/cxs503/TensorFVM/blob/3b62569dcd4dd951f0d305ee0be2e3eeb1681537/docs/GAP-FVM-TWOPHASE/HYSING-TWO-GRID-SPEED-AND-SKIRT.md) · [复现与三组轮廓数据](https://github.com/cxs503/TensorFVM/blob/e968b2c819284a7dcb92a27b98114db69dfe3d29/docs/GAP-FVM-TWOPHASE/HYSING-24-SPEED-AND-COVERAGE.md)

| 格式 | 每直径格数 | 对三组均值的速度 RMS（mm/s） | 三组平均裙部覆盖率 | 平均裙部对称差（cm²） | 固定面积后的位置额外误差（cm²） |
|---|---:|---:|---:|---:|---:|
| 压力子格与速度增量 | 16 | 3.653 | 0.000% | 33.776 | 2.372 |
| 压力子格与速度增量 | 24 | 2.396 | 1.363% | 44.380 | 16.296 |
| 父网格与毛细面力做功 | 16 | 4.199 | 32.598% | 48.685 | 13.324 |
| 父网格与毛细面力做功 | 24 | 2.333 | 7.618% | 59.252 | 25.246 |

三组参考自身的速度 RMS 分歧为 2.241 mm/s。两种格式加密后，速度误差均降低，裙部面积对称差均增大。对压力子格格式，24 格的面积偏差使理论最小对称差增加 0.223 cm²，固定该面积后，实际界面位置又增加 16.296 cm²。下一项优先核查裙部气体被输运到哪个位置，保留三组原始轮廓、单位和各组覆盖率。[误差分解](https://github.com/cxs503/TensorFVM/blob/e968b2c819284a7dcb92a27b98114db69dfe3d29/docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_24_speed_and_coverage_leaders.json)

作为受控对照，只将压力积分的 PLIC 法向改成输运使用的 Youngs 法向。16 格时速度 RMS 从 4.199 降至 4.144 mm/s，裙部覆盖率从 32.598% 降至 19.548%。保留这两项读数作为 24 格新计算的对照。两组网格和三个参考组共同约束下一次格式选择。[求解器归档](https://github.com/cxs503/TensorFVM/blob/73ee4c0d89fad5e64d350c78d68f8a434bb7ca6b/docs/GAP-FVM-TWOPHASE/HYSING-PRESSURE-TRANSPORT-NORMAL.md)

### 三张网格的压力法向对照与 DH36 零载复核

- 工况二共用 Youngs 界面法向时，每直径 24 格的速度 RMS 从 2.333 降到 2.217 mm/s，三组平均裙部对称差从 59.252 降到 54.182 cm²。TP2D 裙部的覆盖率降到零，MooNMD 升到 26.414%。保留各组覆盖率，结合高度分层和分时段净输运确定后续界面算法。[三网格独立轨迹及复现](https://github.com/cxs503/TensorFVM/blob/75c4a61939681b9ae7f78b604b78e45549cca538/docs/GAP-FVM-TWOPHASE/HYSING-PRESSURE-TRANSPORT-NORMAL-24.md)
- DH36 钢板在 32×16 网格上达到 3 MPa，粗、细阶梯峰值挠度分别为 27.19591、27.19356 mm。用相对横向剪切位移计算时，最后平衡压力分别为 35.91180、36.00121 Pa，两条路径均只完成 3 个卸载目标中的 2 个。32×16 网格的永久变形仍待零载平衡验收。[原横向剪切与两级网格](https://github.com/cxs503/TensorFEM/blob/76d8f6eec2016cb74b7c84d6faebdb47ccd07ca1/docs/DH36-ORIGINAL-SHEAR-MESH-ENDPOINTS.md) · [相对剪切的终点](https://github.com/cxs503/TensorFEM/blob/e10394573e3955b7abb370b8c6d63c220fac1804/docs/DH36-3MPA-ZERO-EQUILIBRIUM.md)
- 倾斜弹塑性壳单元的 12 组刚体平移核验中，改在全局坐标先求位移差，最大应力变化从 37.65555 Pa 降至零。接下来的钢板整体验证沿用原材料、加载阶梯和牛顿收敛阈值，检查整块钢板能否卸载到零。[单元工况与量化误差](https://github.com/cxs503/TensorFEM/blob/a373580b60bc3e5bc5c23ed956bcad901b5aefab/docs/benchmarks/shell4-rigid-translation/README.md)

### Hysing 裙部的横向位置、选步与输运重建

在三秒末态，取 24 格网格上平均缺失和多算气体最多的高度带 0.5625–0.625 m。以槽中心线为原点，用气相面积加权求平均半径。父网格毛细面力格式的气体比 TP2D 和 FreeLIFE 分别更靠近中心线 32.508、44.708 mm，压力子格格式分别偏内 18.332、30.532 mm。MooNMD 在该带的参考面积为零，无法定义归一化距离。每格从 4 条细分至 16 条，所有可比较组合的径向 W1 最大变化为 0.1672 mm。[横向位置与逐组面积](https://github.com/cxs503/TensorFVM/blob/8825654b72113d226c95d219e3f08fe43bfcec0c/docs/GAP-FVM-TWOPHASE/HYSING-SKIRT-LATERAL-DISTANCE.md)

在压力和输运共用 Youngs 法向的格式下，仅在 1.5–2.25 s 窗口内起步时将时间步减半。24 格速度 RMS 从 2.2169 降至 2.1959 mm/s，裙部平均面积对称差却从 54.1818 增至 59.2732 cm²。16 格裙部对称差从 56.2095 变为 56.3909 cm²。两张网格的完整加密轨迹各自独立复算两次，窗口前分别有 1486、3324 个完全相同的时间步。[选步对照与原始轨迹](https://github.com/cxs503/TensorFVM/blob/22e9f674eae4efe0714bf154f09520136a529259/docs/GAP-FVM-TWOPHASE/HYSING-PEAK-TRANSFER-TIME-STEPS.md)

在相对动量 RT0 格式上保持压力重建不变，单独切换相输运的局部体积拟合。每直径 8 格时，LVIRA 的裙部平均面积对称差为 164.666 cm²，比 Youngs 的 172.964 cm² 小。加密到 16 格后，LVIRA 与 Youngs 的该项误差分别为 61.967 与 59.164 cm²，速度 RMS 分别为 5.268 与 4.796 mm/s。下一项在同一高度带内，按离中心线的距离划分控制体，分别核算径向净通量和从上下边界进入的气量，复核末态气体偏内的来源。[斜面解析控制、安装包与三组速度和轮廓](https://github.com/cxs503/TensorFVM/blob/f2739214513cc6286e3235af57d946c10921f06f/docs/GAP-FVM-TWOPHASE/HYSING-RT0-LVIRA-TRANSPORT.md)

### 双层波振幅与气泡裙部的横向错位

- 在有限深度方槽内，从静止释放小幅余弦界面，使用独立的双流体线性解复核 0.15 s 振幅。每边 64 格时，重建黏性应力将增长模态的有符号误差从 +0.001934 降到 +0.000363，恢复模态从 -0.004426 变为 -0.001988。[求解器归档](https://github.com/cxs503/TensorFVM/blob/16f2dc0ada3c3146da410967ca7c53ff326ee306/docs/GAP-FVM-TWOPHASE/RT0-VISCOUS-WAVE-HISTORIES.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/3ebc20cedbdd390cda5776da65367674cdcd3dd2/docs/RT0-VISCOUS-WAVE-HISTORIES.md)
- 每直径 16 格的三秒气泡采用同一应力模型后，TP2D 参考轮廓上移 10.05 mm 可对齐整泡质心，裙部面积差从 41.27 变为 41.27 cm²。原始偏差中，同行不同单元的横向错位贡献 27.76 cm²。下一项对照固定压力与应力算子，分别更换相输运法向与终态测量法向。[求解器归档](https://github.com/cxs503/TensorFVM/blob/06a832637d5f76ea611231c024faaf9e096f0f15/docs/GAP-FVM-TWOPHASE/HYSING-SKIRT-PLACEMENT-16.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/85b0e37240e10069d1720dc5a08fcbad99775804/docs/HYSING-SKIRT-PLACEMENT-16.md)

### DH36 钢板在两张网格上达到零载

壳单元先在全局坐标中形成相对位移，再变换到局部坐标。保持 2 × 1 × 0.020 m 钢板、中央 0.5 × 0.5 m 压力区、−20 °C 屈服应力 374.2 MPa、1 GPa 硬化和九层厚度积分固定。24×12、32×16 网格上的粗、细加载阶梯均达到 3 MPa，再完成三个卸载目标，末压均为 0 Pa。各路径均复核了早期加载记录和同网格的独立弹性屈服根。[四条路径的工况和复现](https://github.com/cxs503/TensorFEM/blob/d0659a25b132e5c12beee672eec0270e24e7e73c/docs/DH36-3MPA-SPRINGBACK-MESH.md)

| 网格 | 粗阶梯永久挠度（mm） | 细阶梯永久挠度（mm） | 首次屈服压力与弹性根的差（Pa） |
|---|---:|---:|---:|
| 24×12 | 9.881092 | 9.874506 | +0.46735 |
| 32×16 | 9.929942 | 9.923737 | +0.65188 |

同一细阶梯从 24×12 加密至 32×16，永久挠度增加 0.049231 mm。固定 32×16 网格细化加载阶梯，永久挠度减小 0.006204 mm。这四条曲线回答了给定 3 MPa 峰载下的回弹问题，极限载荷仍待独立测量。[逐路径终点与量化误差](https://github.com/cxs503/TensorFEM/blob/d0659a25b132e5c12beee672eec0270e24e7e73c/docs/assets/gap_pp3_von_karman/dh36-translated-gradient-mesh-summary.json)

位移控制另有一项实测误差。对解析零压位置为 1 m 的理想弹塑性弹簧，原搜索把反向屈服试探当成加载历史，报告 0.725098 m。回退试探并从最后接受的正载状态继续后，得到 1.000098 m。在 8×4 DH36 板的两个塑性工况中，位移搜索的终点分别比独立八步力控制的零压位移高 0.044350 mm、低 0.009912 mm。后续用实际零压力平衡核验默认停步容差留下的误差。[解析弹簧与钢板双控制验证](https://github.com/cxs503/TensorFEM/blob/bee47a4556e2f7a48a6b3a6e233ecbf032cf49a2/docs/benchmarks/displacement-unload-history/README.md)

### Hysing 工况二的单位换算与压力法向

在 1 × 2 m 槽中，将直径 0.5 m 的气泡从静止推进至 3 s。采用 LVIRA 体积拟合时，先从 SI 材料表构造相间比值，再把计算密度单位从 1 换为 999 kg/m³。每直径 8、16 格的两次完整计算分别接受 766、2996 步，时间、体积分数与速度在每个接受步均一致；两种计算单位的 SI 压力最大差为 2.274 × 10⁻¹³ Pa。按旧顺序换算，16 格时接受时刻最大偏差为 3.511 × 10⁻⁶ s，速度最大偏差为 0.003524 m/s。这一核验覆盖指定换算和两张网格。[工况与单位回归](https://github.com/cxs503/TensorFVM/blob/d5fa525dfa67ffa34fe24e8f94b6d988160e7357/docs/GAP-FVM-TWOPHASE/HYSING-LVIRA-DENSITY-UNIT-CLOCKS.md)

在液相参照的隐式应力格式上固定 Youngs 相输运，改用相输运法向组装压力。每直径 16 格时，相对 TP2D、FreeLIFE、MooNMD 平均速度的 RMS 误差从 4.796 增至 4.864 mm/s，平均裙部面积对称差从 59.164 增至 59.722 cm²。下一项在 24 格上独立复算，并结合选定高度带的径向、竖向通量分解，检查面积误差来自何处。[压力法向与裙部覆盖](https://github.com/cxs503/TensorFVM/blob/d5fa525dfa67ffa34fe24e8f94b6d988160e7357/docs/GAP-FVM-TWOPHASE/HYSING-MATCHED-SPECIFIC-PRESSURE.md)

### DH36 卸载的平衡误差与部分加载历史

对 8×4 四层壳板的三个加载水平，显式指定零外载并继续求平衡后，末压均为 0 Pa。中心挠度相对独立八步力控制卸载的最大差为 1.25 × 10⁻¹⁶ m。另一个小位移算例在大增量中接受位移比 1.75 的子步，随后触发控制保护。修复前终点记录比内部位移超前 18.4951 mm，导致零压卸载丢失了 0.599109 mm 的永久变形。保留最后成功子步后，全部节点自由度、积分点塑性应变和零压永久挠度与直接加载至同一末点的独立路径一致。两项结果验证离散路径和内部状态的一致性；钢板极限载荷仍需独立参考。[零压平衡](https://github.com/cxs503/TensorFEM/blob/d1e6197ae5d7854a69aa8b99117af5490034168d/docs/benchmarks/displacement-unload-history/ZERO-LOAD-EQUILIBRIUM.md) · [部分加载的回归](https://github.com/cxs503/TensorFEM/blob/d1e6197ae5d7854a69aa8b99117af5490034168d/docs/benchmarks/displacement-unload-history/PARTIAL-LOADING.md)

### Hysing 工况一、二的压力法向与裙部输运

工况一每直径 16 格，固定同一隐式黏性应力，只将压力界面法向从 ELVIRA 换成相输运用的 Youngs 法向。0.01–3 s 上升速度相对三个独立参考的均方根误差由 2.0426 变为 2.0404 mm/s。对 TP2D 的三秒整泡面积对称差由 108.470 变为 108.459 cm²。工况二在 24 格上，速度误差由 3.511 降到 3.422 mm/s，裙部平均面积对称差由 55.456 降到 53.123 cm²。两种格式对 TP2D 裙部的覆盖率都为零。保留分组覆盖率作为后续界面改进的验收量。[工况一三组曲线和整泡轮廓](https://github.com/cxs503/TensorFVM/blob/0d2fd9c0e7053f3d8b697f455a6be4bc12348459/docs/GAP-FVM-TWOPHASE/HYSING-CASE1-SPECIFIC-PRESSURE.md) · [工况二三张网格](https://github.com/cxs503/TensorFVM/blob/8816e0d3625bb3ac99fde540cbe576872e49f7a3/docs/GAP-FVM-TWOPHASE/HYSING-MATCHED-SPECIFIC-THREE-GRIDS.md)

在工况二 0.5625–0.625 m 高度带、距中心线至少 0.25 m 的外侧区，24 格父网格毛细面力格式的累计径向输入为 88.6944 cm²、竖向输入为 −78.8541 cm²，末态留下 9.8403 cm²。二倍压力子格格式的末态为 8.8201 cm²。与同区域 TP2D、FreeLIFE、MooNMD 的 17.5682、21.7910、0 cm² 分别对照。八个径向控制体、十二个时间窗中的最大绝对收支残差为 1.58 × 10⁻¹⁷ m²。三组公开轮廓只约束末态面积。[原始面通量、末态轮廓与守恒回归](https://github.com/cxs503/TensorFVM/blob/e79242678e49a025eb9a7c7b58d2d2121ba8ff94/docs/GAP-FVM-TWOPHASE/HYSING-SKIRT-RADIAL-FLUX.md)

### DH36 加载路径的局部承载力与厚度积分

对 8×4 四层钢板，位移控制改用各积分点当前的硬化强度判定截面弯矩。在 1 GPa 硬化模量下，原判据止于位移比 4，局部判据可达到 6。独立压力控制验算显示，同一组压力下的中心挠度对厚度积分敏感。保持几何、材料与收敛容差相同，在两条加载阶梯上，中点加层内弯曲修正的最大双控制差为 18.7666 mm，纯中点为 2.324 × 10⁻¹² m，层内双高斯点为 2.273 × 10⁻¹² m。这组小位移模型验证截面积分与路径一致性。实际结构的极限载荷仍待独立参考；3 MPa 卸载的网格敏感性继续用几何非线性板单独评估。[局部流动强度判据](https://github.com/cxs503/TensorFEM/blob/4922365b4f0ea6a7aab0f432317664c146283f9f/docs/benchmarks/displacement-unload-history/HARDENED-SECTION.md) · [三种积分方法复现](https://github.com/cxs503/TensorFEM/blob/4ff6a93287f058ba7e885544fa13dc73f14fa90d/docs/benchmarks/displacement-unload-history/THICKNESS-QUADRATURE.md)

### 压力子格、梁面间距与 ONRT 排水量的验收进展

| 工况 | 已复现的结果 | 下一项验收 |
|---|---|---|
| Hysing 工况二，0.01–3 s | 每直径 16 个输运单元，把每轴压力子格由 1 改为 2，裙部平均面积差从 59.722 降至 31.997 cm²，速度 RMS 从 4.864 增至 9.437 mm/s。加密后三个参考组的裙部覆盖率均接近零。8 格安装包在两种密度单位下的 78 个物理采样点一致。 | 以静止圆泡的解析压差和零速度检查张力离散，再在相同压力空间比较三秒上升速度和参考裙部覆盖率。[工况与附件](https://github.com/cxs503/TensorFVM/blob/940c033dddbb50067c6e79e92c9e8864c9c9e113/docs/GAP-FVM-TWOPHASE/HYSING-IMPLICIT-PRESSURE-SUBCELLS.md) |
| FSI2，10 mm 粒距，半格固支 | 启动至 25 s 的 48,077 步中，梁面到下、上壁的最小距离分别为 3.011、15.133 mm。15–25 s 满足周期计分条件，横向半振幅为 184.724 mm，较 80.60 mm 参考高 129.2%。同粒距整格固支在 11.20652–11.20704 s 首次越壁。 | 用后续 25–35 s 窗口复核半格固支的振幅、周期与流体力，并继续逐步检查壁面距离。[间距与首个越壁区间](https://github.com/cxs503/TensorSPH/blob/6effcfa7c7c6708f60d4380a49cf4a68f19d183b/docs/xval_fsi2/FINE-CLAMP-CLEARANCE-48077.md) · [四组同窗对照](https://github.com/cxs503/TensorSPH/blob/6effcfa7c7c6708f60d4380a49cf4a68f19d183b/docs/xval_fsi2/HALF-CLAMP-SPACING-25S.md) |
| ONRT，5.494 m 吃水 | 固定 154 m/文件单位，在五种曲面采样密度下重建 80 个裁剪面和 52 个独立面。每米 2 个样本时体积为 8602.363 m³，每米 8 个样本时为 9355.539 m³；后者分别比 NMRI 质量换算值及 SIMMAN 体积值高 12.724% 和 9.975%。五组网格均闭合。 | 固定原始几何与尺度，分开检验半宽场的外包络、附体和水线插值对排水量的贡献。每次继续报告两个来源的误差。[几何与量化复算](https://github.com/cxs503/TensorCAD/blob/fc6a17e9cbfab429f60449ab13621b11a861f803/docs/benchmarks/onrt-mixed-patches/README.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/b0e05bc48e92578686d585888b99a806323a3ff4/docs/ONRT-MIXED-PATCHES.md) |

### 静力压差、运动梁压力外推与设计水线的复核

| 工况 | 已复算的量化误差 | 后续验收量 |
|---|---|---|
| Hysing 工况二 | 静止气泡的解析压差为 7.84 Pa。每直径 16 格、每轴 2 个压力子格时，界面张力积分的寄生速度在原圆心为 0.00689 mm/s，向右、向上分别移动 ¼、⅜ 格后为 0.01538 mm/s。恢复重力，在同一压力网格把面力改为界面张力积分，三秒轨迹的速度 RMS 从 9.4373 增至 9.7411 mm/s，三组裙部覆盖率均近零。 | 用相同圆心偏移和独立的三组上升气泡轮廓检验曲率估计。分别报告静力压差、窗口最大速度、三秒速度 RMS 与裙部面积，核对网格加密后的变化。[静止圆泡](https://github.com/cxs503/TensorFVM/blob/062195b27158336d24b98aaed7760c7e28239352/docs/GAP-FVM-TWOPHASE/HYSING-RESTING-DISC-GRID-OFFSETS.md) · [三秒轨迹](https://github.com/cxs503/TensorFVM/blob/639355707db6d5979e30985c0866d90edbcdefdd/docs/GAP-FVM-TWOPHASE/HYSING-SPECIFIC-INTERFACE-TRACTION.md) · [中文复算教程](https://github.com/cxs503/TensorAcademy/blob/48c5b143227f4c3536d5a0958c0ccb4ce3f27032/docs/HYSING-RESTING-DISC-GRID-OFFSETS.md) |
| FSI2 运动梁 | 从 25.00004 s 的同一状态续算 120 步，单侧核平均和单侧压力平面拟合的升力系数范围分别为 −133.31～256.66 和 −1441.49～1011.14。首次受力计算中，独立的奇异值分解复核了 70 个测站，其中 29 个测站的压力外推值超出邻居范围。 | 用相同重启状态测量限制压力扰动放大后的系数范围与未收敛步数；继续在完整周期窗口核对升力、梁尖振幅和壁面间距。0.0624 s 的短窗口仅用于定位数值差异。[运动梁轨迹](https://github.com/cxs503/TensorSPH/blob/d98c299c834c28fb25a320b7d2ee7b75ee721e38/docs/xval_fsi2/DEVELOPED-BEAM-AFFINE-TRACTION.md) · [逐站压力](https://github.com/cxs503/TensorSPH/blob/9968517e90b9950cf59fedb58e8155e3a729c5b6/docs/xval_fsi2/DEVELOPED-BEAM-PRESSURE-STENCIL.md) · [中文复算教程](https://github.com/cxs503/TensorAcademy/blob/90731bcec93869ed7a9bf21c5f3ad2da89fee5fa/docs/DEVELOPED-BEAM-PRESSURE-STENCIL.md) |
| ONRT 设计水线与排水量 | 船底至设计水面深度为 5.51272 m，相对公开吃水 5.494 m 高 0.341%。每米 8 个曲面样本、纵向和垂向间距 0.5 与 0.125 m 时，完整曲面的排水体积为 9104.82 m³，两张船壳侧面为 8437.39 m³，后者相对 NMRI 与 SIMMAN 分别为 +1.661% 和 −0.818%。 | 保持设计水线及单位固定，量化孔洞补齐和半宽场插值对完整船型体积的影响，继续分别核对两个来源。[水线平移控制](https://github.com/cxs503/TensorCAD/blob/3adc65ab53e2eb05267cabf9ca73df82da43c220/docs/benchmarks/onrt-mixed-patches/WATERLINE-DATUM.md) · [两种曲面选择](https://github.com/cxs503/TensorCAD/blob/baae9197bc2511ced8574022a63b37f11287beea/docs/benchmarks/onrt-mixed-patches/BARE-SHELL.md) · [中文复算教程](https://github.com/cxs503/TensorAcademy/blob/0dbea35231e57c2b71dbd5d62fb232685a9431cb/docs/ONRT-WATERLINE-DATUM.md) |

### 用局部压力和留出测站复核两项数值改动

- **Hysing 工况二**　每直径 16 格、圆心右移 ¼ 格并上移 ⅜ 格时，由三列改用五列高度后，圆周初始压差的有符号平均偏差由 -0.06551 变为 -0.02402 Pa，空间标准差由 0.02426 增至 0.04212 Pa。静止工况第 40 步的空间最大寄生速度由 0.01538 增至 0.02557 mm/s。恢复重力后，3 s 轨迹的上升速度 RMS 误差由 9.7411 变为 9.8678 mm/s，裙部平均对称差均为 31.9966 cm²。下一轮验收同时保留圆周误差分布、速度史和终态轮廓。[静止与上升气泡](https://github.com/cxs503/TensorFVM/blob/85201c3b2404ad612792040d39270c135f6b5958/docs/GAP-FVM-TWOPHASE/HYSING-FIVE-HEIGHT-INTERFACE-TRACTION.md) · [圆周积分回归](https://github.com/cxs503/TensorFVM/blob/85201c3b2404ad612792040d39270c135f6b5958/docs/GAP-FVM-TWOPHASE/HYSING-CIRCLE-TRACTION-SPREAD.md) · [中文圆泡案例](https://github.com/cxs503/TensorAcademy/blob/ccf770bd6fdd09a16b2fa0b1cb4a16a530d20053/docs/HYSING-CIRCLE-TRACTION-SPREAD.md)
- **ONRT**　每米 8 个曲面样本、最大网格间距 0.5/0.125 m 时，完整船型上的半宽留出误差由线性的 0.3039 m 变为保形三次的 0.3027 m；对应网格排水体积由 9104.82 变为 9108.50 m³。相对 NMRI 8299.5 m³ 和 SIMMAN 8507 m³ 的独立参考，这次插值更改仅移动了 3.69 m³。下一轮保持采样和水线固定，分区域核查曲面包络合并造成的体积差。[八组曲面与插值对照](https://github.com/cxs503/TensorCAD/blob/cd33a842d10162ead1dafa22f93f7a573d320b0e/docs/benchmarks/onrt-mixed-patches/HERMITE-WATERLINES.md) · [中文水线案例](https://github.com/cxs503/TensorAcademy/blob/ccf770bd6fdd09a16b2fa0b1cb4a16a530d20053/docs/ONRT-HERMITE-WATERLINES.md)

### 在固定压力网格上区分黏性应力误差，按曲面来源核对 ONRT 排水量

| 工况 | 已复核结果 | 下一项验收 |
|---|---|---|
| Hysing 工况二 | 每直径 24 格时，每轴压力子格由 1 增至 2，上升速度 RMS 误差由 3.4217 增到 9.5657 mm/s。裙部平均对称差由 53.1230 降到 31.9966 cm²，但三组参考裙部的覆盖率均低于百万分之一百分点。 | 保持 2×2 子格固定，在 8 和 16 格完整轨迹上分别核查黏度取值网格、应力法向和方向动量通量的影响。每组同时报告速度史、裙部面积与三个参考轮廓的交集。[三网格记录](https://github.com/cxs503/TensorFVM/blob/32bbb6e745c368fd688b8dce0de56c03f7213965/docs/GAP-FVM-TWOPHASE/HYSING-IMPLICIT-PRESSURE-SUBCELLS-24.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/38a640124c04cba3bcc16356f08ebb9969bd8120/docs/HYSING-IMPLICIT-PRESSURE-SUBCELLS-24.md) |
| 黏性牵引解析对照 | 每轴 64 个应力单元、界面法向角 30°、黏度比 100 时，ELVIRA 父格重建下，继承压力法向将归一化力残差从 0.048076 降至 4.36e-14。Youngs 父格重建下，相同改动将残差从 0.87278 增至 2.3655。 | 在相同父格材料几何上比较子格重新拟合与继承法向的 3 s 工况；两种处理都需满足压力、速度和材料单位回归。[96 组斜层验证](https://github.com/cxs503/TensorFVM/blob/32bbb6e745c368fd688b8dce0de56c03f7213965/docs/GAP-FVM-TWOPHASE/HYSING-PRESSURE-ALIGNED-STRESS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/38a640124c04cba3bcc16356f08ebb9969bd8120/docs/HYSING-PRESSURE-ALIGNED-STRESS.md) |
| ONRT 包络体积 | 每米 8 个曲面样本、最大纵向和垂向间距 0.5/0.125 m 时，完整船型与两张侧壳的半宽积分差为 667.15 m³，其中 72.1% 在最高纵坐标四分区。按先裁剪面、后独立自由面的次序，该区分别增加 205.97 和 274.95 m³。 | 用该区实际湿截线复核单一半宽包络跨过的空隙，独立对照 NMRI 和 SIMMAN 排水体积，并在有间隙的解析截面上验证积分。[逐组曲面记录](https://github.com/cxs503/TensorCAD/blob/69c21a74652602fdde043f8bd262e8b7b38cc5df/docs/benchmarks/onrt-mixed-patches/BOUNDED-SHEETS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/38a640124c04cba3bcc16356f08ebb9969bd8120/docs/ONRT-BOUNDED-SHEETS.md) |

### 曲率平滑对气泡形状的影响与原始船体曲面的逐点对照

- **Hysing 工况二**　相同的五列高度曲率、每直径 16 格和每轴两个压力子格下，加入一次相邻混合单元间的守恒曲率交换后，偏心静止圆泡的峰值寄生速度由 0.02557 降到 0.02438 mm/s。3 s 上升轨迹的速度 RMS 误差由 9.86783 降到 9.85010 mm/s，三组参考裙部平均对称差仍为 31.99657 cm²。在波长 1 m 的解析余弦界面上，64 格、零相位的压差 RMS 误差由 0.049680 增到 0.062863 Pa。继续以三组独立轮廓复核黏性应力和相输运的改动，同时保留变曲率压差检验。[工况、两次复算与误差](https://github.com/cxs503/TensorFVM/blob/889fc9215519afd82e6f18d433a0c61b7b33ed4a/docs/GAP-FVM-TWOPHASE/HYSING-CONSERVATIVE-CURVATURE.md)
- **ONRT**　固定 5.494 m 吃水，在 6 个测站和 4 个高度将半宽网格与原始 IGES 曲面直接求交。两种求交顺序的交点坐标最大差为 3.51 µm。24 个选定节点的网格半宽 RMS 误差为 1.545 m，其中 x=134.591 m、高出名义龙骨 0.749 m 处低估 4.017 m。在 x=144.582 m 的三个较低节点，横线均未击中曲面，填补后的网格仍给出正半宽。下一步以截面几何约束半宽补齐，在同一组节点复核，并以独立测站检验泛化。原始 IGES 由 132 个面组成，湿区体积仍需闭合性证据。[工况、交点和逐点误差](https://github.com/cxs503/TensorCAD/blob/5d75776dcadbc5e9843080069293908e17f1bdcf/docs/benchmarks/onrt-mixed-patches/CAD-CROSSINGS.md)

### FSI2 的 25–35 s 窗口与瞬时速度超限

半格固支、10 mm 粒距的 67,308 个接受步均有上下梁面间距记录；从启动到 35 s，梁面到下、上壁的最小间距分别为 3.011 和 11.816 mm。25–35 s 窗口有 19,232 个样本，梁尖横向半振幅为 165.789 mm。周期性检查通过，但从 28.31452 到 28.32336 s，流体最大速度连续 18 步超过模型声速 5 m/s，峰值为 5.23249 m/s。这 18 步的界面迭代均报告收敛。按既有速度判据，细粒距窗口暂缓相对 80.60 mm 参考振幅的评分。同固支、20 mm 粒距在同一窗口可评分，半振幅为 44.259 mm。

下一项验收从已核对的 25 s 检查点重放至超限区间，逐步核对原始时间史，定位高速粒子的坐标、局部边界距离和超限粒子数。35–45 s 窗口继续按原判据独立检查。现有壁面距离和界面迭代结果不足以解释局部速度峰值。[四组固支与粒距的工况及回归记录](https://github.com/cxs503/TensorSPH/blob/9142933e032ffeb322314cc1db2f8a5fafa230d7/docs/xval_fsi2/HALF-CLAMP-SPACING-35S.md)

### 用完整轨迹与局部闭合性复核两项精度改进

- **Hysing 工况二**　当顶点相邻四个单元都有高度函数估计时，对四个估计值作对称插值。在每波长 128 格、零相位的解析余弦界面上，压差 RMS 由 0.022408 降至 0.001762 Pa。在每直径 16 格、每轴两个压力子格的 3 s 轨迹上，上升速度 RMS 由 9.86783 降至 9.60472 mm/s；对三套参考轮廓的终态裙部平均对称差仍为 31.99657 cm²。运动裙部继续单独验收，下一步在应力法向对照中核查参考裙部的实际重叠。[解析曲率检验](https://github.com/cxs503/TensorFVM/blob/c4355370e34f72307fc634e4c9c6a94664d08d7d/docs/GAP-FVM-TWOPHASE/HYSING-GRAPH-VERTEX-JUMP.md) · [两档网格的完整轨迹](https://github.com/cxs503/TensorFVM/blob/c4355370e34f72307fc634e4c9c6a94664d08d7d/docs/GAP-FVM-TWOPHASE/HYSING-GRAPH-VERTEX-TRAJECTORIES.md)
- **ONRT 排水体积**　在 312 × 45 个节点用三角面求交后，外包络积分从 9111.000 降至 8842.093 m³，仍比 NMRI 及 SIMMAN 参考分别高 6.538% 和 3.939%。在 x=134.591 m、高出名义龙骨 0.749 m 处，第 6、7 号组件的闭合截线弦长合计 1.210267 m，内侧端点相距 7.589179 m。中央组件另有交点。在同一测站对第 2、3、5 号组件的曲线端点采用 1 mm 配对容差后，两条水下自由端仍相距 0.494754 m。任何基于封口的湿面积应注明封口几何，并对照独立的型线或截面数据。[全船积分与双参考](https://github.com/cxs503/TensorCAD/blob/98cf1d7a0c40c2fb198d2b08055609ad9b2ecd35/docs/benchmarks/onrt-mixed-patches/FACETED-VOLUME.md) · [局部闭合截面](https://github.com/cxs503/TensorCAD/blob/98cf1d7a0c40c2fb198d2b08055609ad9b2ecd35/docs/benchmarks/onrt-mixed-patches/CLOSED-SECTIONS.md) · [中央截面的自由端](https://github.com/cxs503/TensorCAD/blob/98cf1d7a0c40c2fb198d2b08055609ad9b2ecd35/docs/benchmarks/onrt-mixed-patches/CENTRAL-SECTION-GAPS.md)

### 12 月 4 日两种 Hysing 工况的网格误差与验收顺序

- **工况一的轨迹**　在 0.01–3 s 积分速度误差。由每直径 32 格加密到 48 格，多边形积分的上升速度相对三组独立参考均值的 RMS 由 0.56441 降至 0.29706 mm/s，质心高度 RMS 由 1.23631 降至 0.88266 mm。三组速度参考自身的离散度为 0.21662 mm/s。保留各组曲线，按越界时长和幅度定位残余偏差。[求解器工况与回归](https://github.com/cxs503/TensorFVM/blob/019706091e724de37f07e77e2eddd183d01e9e28/docs/GAP-FVM-TWOPHASE/HYSING-CASE1-SUBCELL-FIVE-GRIDS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/60f14e46a10acd660181844472d3dc0b5d44d784/docs/HYSING-CASE1-SUBCELL-FIVE-GRIDS.md)
- **工况一的圆度**　在 48 格的 TP2D 终态参考多边形上，单元内部重建线段之和比原始周长短 0.32537 mm，公共面接缝另计 6.87755 mm。下一项在真实演化的终态体积分数上改变纯相容差，分别与公开多边形及同网格重建结果对照。[求解器工况与回归](https://github.com/cxs503/TensorFVM/blob/735b17d1579293181d551e8f9b31e6b7d57fce26/docs/GAP-FVM-TWOPHASE/HYSING-PLIC-PERIMETER.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/22064155398b5f04107ed040411d261eeb550c6c/docs/HYSING-PLIC-PERIMETER.md)
- **工况二的裙部**　24 格相分数加权与界面长度加权的速度 RMS 分别为 2.16879 和 2.25477 mm/s，裙部平均对称差为 56.98719 和 59.23241 cm²。前一种加权在 16 格的裙部对称差为 54.84906 cm²，速度误差随加密减小，但裙部差异仍在。下一项固定曲率和压力算法，分别在 24 格上回放 Youngs 和 ELVIRA 输运，再与三条终态轮廓逐组对照。[求解器工况与回归](https://github.com/cxs503/TensorFVM/blob/3c4c528a55b8c82fcfa252033a4f1a05cdb911ac/docs/GAP-FVM-TWOPHASE/HYSING-CASE2-CURVATURE-SKIRT-24.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/90f2e4273420a41a46a91d40cc06c526c8f613b8/docs/HYSING-CASE2-CURVATURE-SKIRT-24.md)

### 反向屈服的厚度采样与第二工况的输运法向

- **TensorFEM**　20 mm DH36 板截面在等双轴弯曲下加载至表面首次屈服曲率的 1.7 倍，再向反方向弯曲。连续截面的表面在 −0.03934826 m⁻¹ 反向屈服；每层取两个高斯点时，5、9、17 层的首次可测反向屈服分别在 −0.06267154、−0.05179486、−0.04578830 m⁻¹。使用新加入的分段屈服前沿截面积分，在四条反向路径上，零弯矩残余曲率与独立连续厚度积分的最大差为 5.7×10⁻¹⁶ m⁻¹。下一项同时解除膜力与弯矩，核对自由中面应变和残余曲率，再用于板单元的组合加载验证。[求解器检验](https://github.com/cxs503/TensorFEM/blob/82f4b5b8e96eec1fd0f4e44c5e98e6498a34230b/docs/DH36-REVERSE-YIELD-ONSET.md) · [中文案例](https://github.com/cxs503/TensorAcademy/blob/7c6ad02a55ad947704fd753f53bdfff73aeaccca/docs/DH36-REVERSE-YIELD-ONSET.md) · [求解器检验](https://github.com/cxs503/TensorFEM/blob/e2c88f7d1a0e8eb7bdf3d3dd1742add38ea7f409/docs/DH36-CONTINUOUS-YIELD-FRONTS.md) · [中文案例](https://github.com/cxs503/TensorAcademy/blob/9ab4058171b33d26b3bbd404ae3805358a412705/docs/DH36-CONTINUOUS-YIELD-FRONTS.md)
- **TensorFVM**　第二工况保持曲率与压力算法不变，在每直径 24 格时将输运法向由 Youngs 改为 ELVIRA，速度 RMS 从 2.16879 增至 2.39840 mm/s。三组参考的平均裙部面积差从 56.98719 降至 51.00486 cm²，其中 MooNMD 的面积差由 47.83419 增至 48.17956 cm²。已启动每直径 32 格的独立复算，继续分别评价整体速度、裙部面积约束与剩余形状误差。[求解器检验](https://github.com/cxs503/TensorFVM/blob/1946d64b854be8fcffad8239ed7074b68073f935/docs/GAP-FVM-TWOPHASE/HYSING-CASE2-TRANSPORT-24.md) · [中文案例](https://github.com/cxs503/TensorAcademy/blob/e41b3a91a7ba82c3ee6fc839ea29c4accd767755/docs/HYSING-CASE2-TRANSPORT-24.md)

### 板格极限压力的可判定区间与梁端载荷窗口

- **TensorFEM 截面卸载**　在 20 mm DH36 等双轴壳截面上，从五个组合加载状态分别释放膜力和弯矩。5 层模型的最大残余应变误差为 6.65 微应变、最大曲率误差为 9.00×10⁻⁴ m⁻¹；17 层时分别降至 0.240 微应变和 9.74×10⁻⁵ m⁻¹。以独立条带积分产生的力和弯矩作输入，内力控制求解器可复现五个原始加载状态。[求解器归档](https://github.com/cxs503/TensorFEM/blob/69621d7b9a178286aa74ba1f3480c0780a9ead68/docs/DH36-COMBINED-FREE-RELEASE.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/f5654dac1a89c76ba969b3489392f33955059935/docs/DH36-COMBINED-FREE-RELEASE.md) · [求解器归档](https://github.com/cxs503/TensorFEM/blob/b33cdfcda2dc3127c3d7a784b3a8246f28847d07/docs/DH36-RESULTANT-CONTROL.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/3a44a1f45db25dfd97e71e24768ad7dd792b61cb/docs/DH36-RESULTANT-CONTROL.md)
- **TensorFEM 板格极限压力**　在简支、刚塑性、小挠度 Johansen 模型下，2 × 1 m 均布载荷板的组合静力下界与有限脊线上界为 0.523880 和 0.529146 MPa，最大相对区间为 0.995%。同板中央 0.5 × 0.5 m 载荷斑的区间为 1.197440–2.048945 MPa，仍有 41.56% 的最大相对差。下一项针对局部载荷斑核对更一般的运动学或静力场；带膜力与材料硬化的非线性受载板仍单独比较其载荷–挠度路径。[求解器归档](https://github.com/cxs503/TensorFEM/blob/1030d7757d8bd434c9128b4cc8f63e3a626f09e8/docs/DH36-COMBINED-STATIC-BOUND.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/5d04da20a2e2567227920da4b8b8ff403fb672e6/docs/DH36-COMBINED-STATIC-BOUND.md)
- **TensorSPH FSI2**　20 mm 粒距、流体侧压力、半格固支，在 15–25 s 窗口内使用均匀和梯形端点权重时，梁尖横向半振幅分别为 48.2825 和 53.0232 mm。梯形权重的后半窗与前半窗振幅比达 1.431，暂缓同 80.60 mm 参考振幅计分；均匀权重通过周期检查，幅值偏低 40.10%。两组均已从各自独立的 25 s 检查点续算，下一窗口取 25–35 s，并逐通道核对首 120 个续算步。[求解器归档](https://github.com/cxs503/TensorSPH/blob/978e39c4e893c43432f987363d2c1f598b9f5862/docs/xval_fsi2/FLUID-SIDE-QUADRATURE-25S.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/ea4b5e4ddb247b57c90466fe5daaf0003bc315bb/docs/FLUID-SIDE-QUADRATURE-25S.md)

### Hysing 工况二的速度、裙部和参考高度

- 从每直径 24 格加密到 32 格，Youngs 输运的三组参考平均裙部对称差从 56.99 降到 38.16 cm²，ELVIRA 从 51.00 降到 36.46 cm²。对应的上升速度 RMS 误差分别从 2.169 变为 2.307 mm/s、从 2.398 变为 2.376 mm/s。48 格独立复算继续检验两个指标各自的网格趋势。[求解器归档](https://github.com/cxs503/TensorFVM/blob/ad32a34fcc596072af83865c4529dc2021f96b1c/docs/GAP-FVM-TWOPHASE/HYSING-CASE2-TRANSPORT-32.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/f7e25d310be89f1c3f1fa0f77099449afb317f62/docs/HYSING-CASE2-TRANSPORT-32.md)
- 每直径 32 格时，ELVIRA 相对 FreeLIFE 的三秒末态裙部对称差为 56.94 cm²，其中各高度行的净气相面积差占 46.07 cm²。将参考轮廓竖直移到求解器的质心高度后，总差仍有 53.90 cm²。同一平移操作使 TP2D 的总差从 24.98 升到 25.46 cm²。后续对照保留三个原始轮廓，按高度检查缺失和多余的气体面积。[求解器归档](https://github.com/cxs503/TensorFVM/blob/f1484c45e8dbcb98ef32793fc633cfd388198f6b/docs/GAP-FVM-TWOPHASE/HYSING-CASE2-TRANSPORT-SKIRT-PLACEMENT-32.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/b5953173b1c1f4187894c253819c8c55686dc3b4/docs/HYSING-CASE2-TRANSPORT-SKIRT-PLACEMENT-32.md)

### 局部载荷板的虚功积分与 FSI2 第二测量窗口

- **DH36 板**　在切单元上用精确线性形函数积分装配外力功。旧的面积均分法在 2 × 1 m 板、0.5 × 0.5 m 中央方斑、6 × 4 网格上高估修正机制的外力功 2.78%，修正后的离散压力上界为 2.195307 MPa。将网格边贴合解析塑性铰，6、36、216 个三角形分别优化后均得到 2.048945 MPa。下一项集中于局部载荷的静力下界，保留已验证的脊线上界。[求解器归档](https://github.com/cxs503/TensorFEM/blob/b03457f4dd8471033b07bca7427c10be2e4bccdf/docs/DH36-CLIPPED-PATCH-WORK.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/b7c29867805f022204eaa6a3e54bb49a399270e2/docs/DH36-CLIPPED-PATCH-WORK.md) · [求解器归档](https://github.com/cxs503/TensorFEM/blob/18a71b00470aa1842859883190fa7dc11407d97c/docs/DH36-RIDGE-FITTED-MESH.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/28a96d4a385af9278e678d1b3df458a6f22fa17b/docs/DH36-RIDGE-FITTED-MESH.md)
- **FSI2**　保持 20 mm 粒距、流体侧压力均值、半格固支和反射出口，在 25–35 s 窗口内计算梁尖横向半振幅。均匀权重得到 66.780 mm，升力系数半振幅 158.510，未通过稳态计分门槛。梯形权重得到 36.066 mm，升力系数半振幅 166.709，未通过稳态计分门槛。独立参考半振幅分别为 80.60 mm 和 4.684。以接下来的 35–45 s 窗口复核周期和幅值。[求解器归档](https://github.com/cxs503/TensorSPH/blob/5645e15e9c018852b19063ecbe085b7c15ed3c16/docs/xval_fsi2/FLUID-SIDE-QUADRATURE-35S.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/5ad24bfc08eb65f264c1c851e7f6e5d158a0db78/docs/FLUID-SIDE-QUADRATURE-35S.md)

在上述局部载荷板上，以势函数的旋转 Hessian 构造自平衡弯矩场，核对四组独立虚功与全域 Johansen 屈服上限。中央 0.5 × 0.5 m 方斑的静力下界从 1.197440 提高至 1.330489 MPa，配合经三档网格验证的 2.048945 MPa 上界，剩余相对区间从 41.56% 收至 35.06%。中央 1 × 0.25 m 载荷斑的下界为 1.277269 MPa，上界为 1.902763 MPa。下一步以分段区域上更精确的主弯矩最大值核查当前保守包络。[求解器归档](https://github.com/cxs503/TensorFEM/blob/1419a8dd69cfae75a458d470d7cf88389c774846/docs/DH36-AIRY-PATCH-FIELD.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/c5ccc3ed5a752e414d71a99efaf764438ffe03b2/docs/DH36-AIRY-PATCH-FIELD.md)

对同一批势函数场逐区求实际主弯矩极值后，中央方斑下界由 1.330489 增至 1.343052 MPa，剩余区间为上界的 34.45%；同面积狭长斑下界由 1.277269 增至 1.306298 MPa，剩余区间为 31.35%。两侧趋近各分区边界的独立特征值计算复核了屈服约束。后续需扩充可容许弯矩场来进一步收紧区间。[求解器归档](https://github.com/cxs503/TensorFEM/blob/8b09db536d3193c9dd8a5a324c5341233eedc62b/docs/DH36-AIRY-EXACT-PRINCIPAL.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/75cdc6f08e84023ed2618c6366ad1f5b42ab4f28/docs/DH36-AIRY-EXACT-PRINCIPAL.md)

### Hysing 工况二的启动压力与局部气体库存

- **启动压力**　每直径 24 格，SI 与换算单位各走 538 个接受步到 0.25 s。压力均值偏移为 5.85×10⁻¹⁴ Pa，去均值最大差为 7.45×10⁻⁷ Pa，最大相邻单元压力梯度差为 5.67×10⁻⁵ Pa/m。两次独立复算一致。继续在 1 s 和 3 s 检查单位偏差随时间的变化。[求解器归档](https://github.com/cxs503/TensorFVM/blob/64ecd1eb30201f4619a5da4245d14adf2252db0f/docs/GAP-FVM-TWOPHASE/HYSING-CASE2-PRESSURE-GAUGE-STARTUP-24.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/473c08b1abf8714f355bc1ac2ff8c5e3a94f2e18/docs/HYSING-CASE2-PRESSURE-GAUGE-STARTUP-24.md)
- **终态条带**　在 0.625–0.6875 m 高度带内，三组原始轮廓给出的气体面积范围为 4.48427–18.16348 cm²。每直径 24 格时，Youngs、ELVIRA 分别超出上限 0.09433、1.52525 cm²；加密至 32 格后，两者分别低于下限 4.48427、2.59063 cm²。下一项用逐接受步的底面与顶面净通量检查条带的面积变化，并在 48 格终态复核误差方向。[求解器归档](https://github.com/cxs503/TensorFVM/blob/3dd5e83ef0817f5ddb1e80550a9e17dddfb0f1df/docs/GAP-FVM-TWOPHASE/HYSING-SKIRT-BAND-ENVELOPE.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/645bfa6234ba30f0a734031d604a3660a0442171/docs/HYSING-SKIRT-BAND-ENVELOPE.md) · [求解器归档](https://github.com/cxs503/TensorFVM/blob/196cc290cc1d70fe7171d4d67b1a904c06cab580/docs/GAP-FVM-TWOPHASE/HYSING-SKIRT-BAND-THREE-GRIDS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/cee9d70c65b50453c9652478c469ea21942c9051/docs/HYSING-SKIRT-BAND-THREE-GRIDS.md)

### Hysing 状态回放与 DH36 局部静力界

- **局部裙部**　将 0.625–0.6875 m 高度带分成八个横向箱。24 格 Youngs 右侧参考裙部所在箱比三组上限多 1.913 cm²，整带只多 0.094 cm²。32 格 ELVIRA 在两个参考裙部箱共缺 2.980 cm²，且有 0.389 cm² 位于靠槽中心的相邻箱。逐步收支继续核对这一位置变化。[求解器归档](https://github.com/cxs503/TensorFVM/blob/3a7370dd8855bcb3af043192c33a4c891cccfded/docs/GAP-FVM-TWOPHASE/HYSING-SKIRT-LATERAL-INVENTORY.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/e497b45750a21e8bef5c274a6aa5362d14a9142f/docs/HYSING-SKIRT-LATERAL-INVENTORY.md)
- **单位协变性**　24 格 SI 与换算单位独立推进到 3 s，两次复现原始压力最大差 19.782059 Pa、速度最大差 0.0122912 m/s 和液相分数最大差 0.00601863。两套单位的步数均为 6697。冻结共同相场时，十二组毛细面功的单位差均低于 7×10⁻¹⁴ Pa；清零入流速度与压力后，用两个非均匀相场推进 0.1 ms，去均值压力最大差低于 9×10⁻¹³ Pa。下一项交叉交换独立演化后的相场与速度场并核对压力差。[求解器归档](https://github.com/cxs503/TensorFVM/blob/891b682bbd68e8e9da436b6785774054ceea5c3c/docs/GAP-FVM-TWOPHASE/HYSING-CASE2-UNIT-ENDPOINT-GROWTH-24.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/b4a2f9408fdfa4df1000a3378c35c534702205f1/docs/HYSING-CASE2-UNIT-ENDPOINT-GROWTH-24.md) · [求解器归档](https://github.com/cxs503/TensorFVM/blob/e842a7beb223344f9a7a6c88080c40ad7da5fad7/docs/GAP-FVM-TWOPHASE/HYSING-FROZEN-CAPILLARY-WORK-UNITS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/27fc209c219b90b04642c4b240ce5ea3ee52cb99/docs/HYSING-FROZEN-CAPILLARY-WORK-UNITS.md) · [求解器归档](https://github.com/cxs503/TensorFVM/blob/a133de27f27cc33a439964ed6e1dc89bb319ada1/docs/GAP-FVM-TWOPHASE/HYSING-MATCHED-STATE-STEP-24.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/00d2af892d153e8818e8df881ed74506e423b2d8/docs/HYSING-MATCHED-STATE-STEP-24.md)
- **DH36 静力下界**　用九个自平衡势函数与条带、扭矩场共同承载。优化后逐个核对 Bernstein 系数矩阵主弯矩并作全场缩放，四个独立虚位移复核平衡。中央方斑下界增至 1.538787 MPa，剩余区间为上界的 24.90%；狭长斑下界增至 1.670332 MPa，剩余区间为 12.22%。后续保留已验证区间，检验缩小势函数核区和局部细分对证书的影响。[求解器归档](https://github.com/cxs503/TensorFEM/blob/28c6c9a1a8147e51c7beebd20e7b4739ea418855/docs/DH36-STATIC-MOMENT-BASIS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/1d73a202051c9154a6cacdfed60058af6275a690/docs/DH36-STATIC-MOMENT-BASIS.md)

### 单位换算的终态误差与 FSI2 升力来源

- **Hysing 工况二**　在每直径 24 格、物理时间 3 s 时，分辨界面供体重建的最大压力单位换算差为 19.782059 Pa，界面长度加权为 0.023721 Pa。该项以单位变换后的同一物理解为参考，独立轮廓、上升速度仍分别验收。继续用压力去均值、梯度及交叉初态回放定位误差来源。[求解器归档](https://github.com/cxs503/TensorFVM/blob/b4369d6bb8b759fba7bf5f4fc45b9a3560e4bdae/docs/GAP-FVM-TWOPHASE/HYSING-CASE2-UNITS-24.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/d9dae5de5176c75f973074088f6bb5c4b1309d1c/docs/HYSING-CASE2-UNITS-24.md)
- **FSI2**　在 35–45 s 窗口，均匀、梯形权重的整体系数半振幅分别为 197.659、160.759，独立参考为 4.684。在三个窗口内按整体系数的峰谷同步分解，梁压力占六组半振幅的 69.16%–87.75%。下一项优先核查梁面压力差的空间分布与粒距敏感性。[求解器归档](https://github.com/cxs503/TensorSPH/blob/cc41eea6601bf515bfc7e94e76bc9cca34eba590/docs/xval_fsi2/QUADRATURE-LIFT-PARTITION.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/c069ab228a736547b4dd58cae8cfcee1df1e43a4/docs/QUADRATURE-LIFT-PARTITION.md)

### Hysing 曲率重建的耦合验收与 DH36 板局部受压

- **Hysing 工况二**　每直径 16 格时，在界面长度基础上引入法向夹角权重后，上升速度 RMS 从 4.05734 增至 4.13311 mm/s，末态裙部平均对称差从 55.75027 增至 57.84684 cm²，压力单位换算最大差从 1.54×10⁻⁶ 增至 0.280016 Pa。解析椭圆上的局部改进未转化为该网格的耦合精度改进，保留可选方法并继续核查长度权重在 32 格上的物理误差和单位协变性。[求解器归档](https://github.com/cxs503/TensorFVM/blob/20c1f4f7211eb89d1cb14cc942c1a2c639a6a80f/docs/GAP-FVM-TWOPHASE/HYSING-ANGULAR-CURVATURE-CASE2.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/dcba39aa91f65c43287198c0bbfd49cd5a707e3e/docs/HYSING-ANGULAR-CURVATURE-CASE2.md)
- **Hysing 参考量**　24 格的分辨界面供体方案在 3 s 去均值后仍有 19.7821 Pa 最大差；独立复算得到的平均偏移约为 5×10⁻¹⁴ Pa。继续检查各相区残差、相同物理时刻的压差以及相分数和速度的交叉回放。[求解器归档](https://github.com/cxs503/TensorFVM/blob/43f0a4216b458bbcd0e05ee3ed44b7c1cdc9529b/docs/GAP-FVM-TWOPHASE/HYSING-CASE2-PRESSURE-GAUGE-24.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/8328b23dd7073a8d8232dcc6f8e26478e6761e14/docs/HYSING-CASE2-PRESSURE-GAUGE-24.md)
- **DH36 板**　扩展自平衡弯矩场的核宽至载荷边缘以外，中央方斑下界为 1.544270 MPa，狭长斑下界为 1.684239 MPa。相对独立运动学上界的区间仍有 24.63% 和 11.48%。[求解器归档](https://github.com/cxs503/TensorFEM/blob/d15b8a38f2f1c13c0a10b9e5ec93a6c454120cc3/docs/DH36-PLATE-SCALE-POTENTIALS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/e38fcfbb1d21dd80f09050cd6242cfb6bdd01423/docs/DH36-PLATE-SCALE-POTENTIALS.md)

### Hysing 接收格曲率与 DH36 局部载荷下界

- **Hysing 工况二**　保持输运和表面张力离散不变，将接收格自身界面纳入曲率估计。每直径 16 格的上升速度 RMS 相对三组独立参考从 4.05734 增至 4.15658 mm/s，裙部面积差从 55.75027 增至 61.99907 cm²。8 格的压力单位换算差也由 1.22×10⁻⁶ 增至 0.09868 Pa。在这两个网格上保留原长度权重作为对照，下一项核查 32 格结果。[求解器归档](https://github.com/cxs503/TensorFVM/blob/1c94474243be72311a20fb79cd1a64be6afc17bd/docs/GAP-FVM-TWOPHASE/HYSING-RECEIVER-FACET-CASE2.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/850a4f0bdef916a4037aadfb70d6f88dcf17bce4/docs/HYSING-RECEIVER-FACET-CASE2.md)
- **DH36 板**　在三个中心子区域增加自平衡条带弯矩与扭矩分配自由度后，中央方斑承载下界达 1.585513 MPa，狭长斑达 1.698001 MPa。对照独立运动学上界，区间仍分别有 22.62% 与 10.76%，下一轮优先收紧方斑区间。[求解器归档](https://github.com/cxs503/TensorFEM/blob/da3d6d675d742d44b7d6f9ba002ffe49f3655f62/docs/DH36-STRIP-TWIST-REDISTRIBUTION.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/11aa4db017e9ec62ed952075b5ec43baaee81c2b/docs/DH36-STRIP-TWIST-REDISTRIBUTION.md)

### 工况二的高度误差与分相压力复核

- **质心高度**　每直径 24 格的三条轨迹，末态高度比三组参考均值高 6.83–6.94 mm，同一时间段的速度积分却比参考均值低 1.23–1.44 mm。逐窗口核对起始高度、速度积分和高度闭合差后，九组比较均恢复原始末态误差。[求解器归档](https://github.com/cxs503/TensorFVM/blob/647937d07806c835fb42502da959515edd2d0c1e/docs/GAP-FVM-TWOPHASE/HYSING-CASE2-HEIGHT-CLOSURE.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/93e4f9867c8f363f7a305b3b90e703ca218c833c/docs/HYSING-CASE2-HEIGHT-CLOSURE.md)
- **界面观测**　固定每个单元的气体含量，允许气体任意移动到格内顶部或底部。三条轨迹能修正的最大高度为 0.437–0.457 mm，对 TP2D 仍至少相差 1.89 mm。后续应核查离散输运的一阶矩及压力与速度的耦合，单独提高格内几何观测精度无法闭合高度差。[求解器归档](https://github.com/cxs503/TensorFVM/blob/664361dec2f51c341bda7c337265ef7cde5d682b/docs/GAP-FVM-TWOPHASE/HYSING-CASE2-CENTROID-HEIGHT-BOUNDS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/96707816e1949e3530936e508b0aa7c39e68ce91/docs/HYSING-CASE2-CENTROID-HEIGHT-BOUNDS.md)
- **单位换算**　24 格三秒末态去均值压差的平方和有 76.32% 来自两套计算均为纯液的单元。混合或分类不一致单元占 23.64%，其局部 RMS 为 1.513 Pa，高于纯液区的 0.567 Pa。继续使用共用时钟与单项基准单位对照辨别误差来源。[求解器归档](https://github.com/cxs503/TensorFVM/blob/6a0dc3369abcad235e3d1ee6ef5c07cc3e39372b/docs/GAP-FVM-TWOPHASE/HYSING-CASE2-PHASE-PRESSURE-RESIDUALS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/1683da1bd72e0f048d8a654ba22c46ca5f02184c/docs/HYSING-CASE2-PHASE-PRESSURE-RESIDUALS.md)

### 工况二对齐时刻的压差峰值与 DH36 支承区弯矩

- **Hysing 压力**　以每个 SI 接受步的物理时间为基准，在另外一套独立单位计算的相邻时刻之间逐格插值。24 格计算在 2.95032 s 达到去均值最大压差 82.9994 Pa，同一末段内最近样本与插值的最大差为 1.75498 Pa，两个峰值发生在不同时刻。下一项对比两种曲率供体权重的全时程误差及共用物理步长的对照。[求解器归档](https://github.com/cxs503/TensorFVM/blob/2ffc23f25f68f41249fb997b97292686c42eed86/docs/GAP-FVM-TWOPHASE/HYSING-TIME-ALIGNED-PRESSURE.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/5ce9f67bc3c3dc6c0015e33f905a272f4a10e57d/docs/HYSING-TIME-ALIGNED-PRESSURE.md)
- **Hysing 气体垂直分布**　保持每格气量，长度加权的 24 格解与 TP2D、FreeLIFE、MooNMD 三条原始末态轮廓之间的最小垂直搬运距离下界分别为 4.565、14.970 和 4.284 mm。上下相反的位移无法在这一指标中抵消。已进入相同曲率的 LVIRA 输运验证。[求解器归档](https://github.com/cxs503/TensorFVM/blob/55a52f95bf41f57d3302b0875c728162c16c373a/docs/GAP-FVM-TWOPHASE/HYSING-FRACTION-TRANSPORT-BOUNDS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/aadaca85209e7dd089709f35181f7b91d15e6347/docs/HYSING-FRACTION-TRANSPORT-BOUNDS.md)
- **DH36 板**　延伸自平衡弯矩场至支承边后，0.5 × 0.5 m 中央方斑的静力下界从 1.585513 增到 1.926288 MPa，距独立运动学上界的剩余区间由 22.62% 降至 5.99%。1 × 0.25 m 狭长斑下界达 1.860720 MPa，剩余 2.21%。下一项增加未受载区域的四分之一跨距并复核虚功与主弯矩。[求解器归档](https://github.com/cxs503/TensorFEM/blob/8360410fa3cd8fcf1b23e383ef748648b4bc1517/docs/DH36-SUPPORT-REGION-REDISTRIBUTION.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/1e9f47d9d9797bcd99c2c9735f4fb4a86451a621/docs/DH36-SUPPORT-REGION-REDISTRIBUTION.md)

### 曲率切向插值与钢板四分之一跨距

- **Hysing 曲率**　在接收界面的切向两侧寻找已解析的高度函数，按中点的切向坐标插值。规则能精确重建沿切线线性变化的曲率。对齐网格的 4:1 椭圆，64 格每边时归一化转角误差由 29.701% 降至 23.232%，32 格时却由 60.055% 增至 61.382%。保留可选规则，已启动两档网格的真实气泡轨迹和独立单位对照。[求解器归档](https://github.com/cxs503/TensorFVM/blob/17bdfab2e65bef598a9544e50f9f14ae9240ed82/docs/GAP-FVM-TWOPHASE/HYSING-TANGENT-BRACKET-DONORS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/79e16cf64ba0933ce513b73fb48869125ceaa7bb/docs/HYSING-TANGENT-BRACKET-DONORS.md)
- **DH36 塑性承载**　在载荷斑与支承之间的四分之一、四分之三处增加自平衡矩形区域后，中央方斑下界由 1.926288 升至 1.954186 MPa，对独立上界的区间由 5.986% 缩至 4.625%。狭长斑下界由 1.860720 升至 1.872766 MPa，剩余区间 1.576%。复核四种虚位移及均布方板解析值。[求解器归档](https://github.com/cxs503/TensorFEM/blob/e97b486729f8f3dc81de1d8a8568ce990f77a227/docs/DH36-QUARTER-SPAN-REDISTRIBUTION.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/d4ec01b1a6217c1e86b9a4d3609b43ff0327aae3/docs/DH36-QUARTER-SPAN-REDISTRIBUTION.md)

### Hysing 物理参考量与板屈服方向数

- **Hysing 单位与参考量**　在两种工况、三套基本单位下运行实际 RT0 入口，六次都恢复 Re = 35、重力速度 0.7 m/s 和惯性压力 490 Pa；工况一和二的 Eo 分别为 10 和 125。十项量的最大相对偏差为 2.23×10⁻¹⁶ 以下。使用 0.37 m、0.43 m/s、823 kg/m³ 时，计算压力单位为 152.1727 Pa。该检查把参数与报告的量纲误差同完整轨迹的单位敏感性区分开。[求解器归档](https://github.com/cxs503/TensorFVM/blob/da857e1e46498923ae2d8f3c4ae116553b4a74d5/docs/GAP-FVM-TWOPHASE/HYSING-DIMENSIONAL-REFERENCE-REPORT.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/b70a90dac471f013aeae3e515eff2c0439841f74/docs/HYSING-DIMENSIONAL-REFERENCE-REPORT.md)
- **DH36 板**　相同内力场与十二次线性规划预算下，初始屈服方向由 48 个减至 6 个，两项局部受压工况的初始不等式从 55,296 条降至 6,912 条。中央方斑新场下界 1.952736 MPa，保留先前更强的 1.954186 MPa；狭长斑为 1.872766 MPa。最终主弯矩仍按谱半径核验。下一项同时细分载荷斑内外的自平衡区域。[求解器归档](https://github.com/cxs503/TensorFEM/blob/174b31ef908b51757351a075d76f11e3bf715f1d/docs/DH36-SIX-DIRECTION-INITIAL-FIT.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/e946a068fee0ba170feb583022bc55db1babd1dd/docs/DH36-SIX-DIRECTION-INITIAL-FIT.md)

### 静止圆泡压力对比和载荷斑内部弯矩细分

- **Hysing 相间压力**　将压力对气相分数做线性拟合，并允许每行具有独立截距。在无重力、0.1 ms 的静止圆泡对照中，工况二在 8、16、24 格上的拟合分别为 7.926395、7.840030 和 7.839164 Pa，解析值为 7.84 Pa。工况一用 98 Pa 独立核验。复算两套单位和直接最小二乘，并检查逐行加压的偏移不影响结果。下一项用成对三秒压力场测背景、相间差和局部残差。[求解器归档](https://github.com/cxs503/TensorFVM/blob/3a9a7625fec67941f1a8e11d3543e70f3a62628c/docs/GAP-FVM-TWOPHASE/HYSING-ROW-ADJUSTED-PRESSURE.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/da8971896683e98ab16b85352c3b148631c0a02c/docs/HYSING-ROW-ADJUSTED-PRESSURE.md)
- **DH36 板**　相同十二次拟合预算下同时细分载荷斑内外，1 × 0.25 m 狭长斑的最强下界从 1.872766 升到 1.875785 MPa，相对独立上界仍有 1.418%。中央方斑本轮新场较弱，保留 1.954186 MPa 下界。[求解器归档](https://github.com/cxs503/TensorFEM/blob/eaaecc15e92fdb0ebf0a4bf0d445c1a20e8930c4/docs/DH36-INNER-OUTER-REDISTRIBUTION.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/499770fecab107a2cddd740baa15af786251430d/docs/DH36-INNER-OUTER-REDISTRIBUTION.md)

### Hysing 工况二的输运误差与毛细压力响应

- 每直径 24 格，使用相同的曲率模型。Youngs、ELVIRA、LVIRA 的速度 RMS 误差分别为 2.169、2.398、2.337 mm/s，末态裙部面积误差分别为 56.99、51.00、46.35 cm²。分别考核速度和外形。[求解器归档](https://github.com/cxs503/TensorFVM/blob/be98db4b43001e2aa41defa38fb95832cce05092/docs/GAP-FVM-TWOPHASE/HYSING-CASE2-RESOLVED-LVIRA-24.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/e51e388688c56a31f7c3209a5747e94a4338426c/docs/HYSING-CASE2-RESOLVED-LVIRA-24.md)
- 保持相同 SI 速度场，将两份相分数分别用于一个 0.1 ms 步长。三秒端点处，用重力与表面张力的组合开关分解去均值压力差方差，毛细项贡献约 99.60%。该值衡量端点的单步响应。下一项在相同相场上比较界面曲率重构。[求解器归档](https://github.com/cxs503/TensorFVM/blob/3d51ec092a0ff109129a7c705994bfb8505aa8da/docs/GAP-FVM-TWOPHASE/HYSING-CASE2-PHASE-PRESSURE-LOADS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/d206e0e6824dc36c415e56bf2157695d78b21be6/docs/HYSING-CASE2-PHASE-PRESSURE-LOADS.md)

### Hysing 工况二的共享步长与切向曲率重构

- 每直径 24 格，两套单位在每个物理时刻共用较小的稳定时间步。三秒末压力差从 19.7821 降至 0.5213 Pa，但 6697 个时间步内的去均值压差峰值仍达 87.7374 Pa。单位一致性须考察全过程。[求解器归档](https://github.com/cxs503/TensorFVM/blob/011c4982346ea5678855ff36c7d15c333b271934/docs/GAP-FVM-TWOPHASE/HYSING-SHARED-STABLE-STEP.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/04e2c155fd68290372ae2e58650a155569571a51/docs/HYSING-SHARED-STABLE-STEP.md)
- 以界面切线两侧的面片估计曲率。每直径 16 格时，上升速度 RMS 误差从长度加权的 4.05734 增至 4.09640 mm/s，裙部面积误差从 55.75027 增至 63.68168 cm²。8 格上外形与速度略有改善，但单位换算末态压差增至 0.1133313 Pa。保留长度加权作为此组比较的基线。[求解器归档](https://github.com/cxs503/TensorFVM/blob/ff463ed20847d76d1779f6ee4bda0cca73f8fe8c/docs/GAP-FVM-TWOPHASE/HYSING-TANGENT-BRACKET-CASE2.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/e3863223362c4ce9b016b24890784aa8f9b104a3/docs/HYSING-TANGENT-BRACKET-CASE2.md)

### 界面曲率的加权坐标系与 FSI2 梁面升力

- Hysing 曲率算子：保留已解析高度函数供体，在余下单元采用加权坐标系拟合。轴比 4、旋转 31° 的椭圆在 32、64、128 格上的弧积分误差分别从 20.461%、24.227%、6.537% 变为 17.719%、24.535%、6.446%。两次复算覆盖 15 个工况；完整气泡速度、形状和单位误差单独验收。[求解器归档](https://github.com/cxs503/TensorFVM/blob/7b1a640ff461a8377c9bf85af1c653c0528e204d/docs/GAP-FVM-TWOPHASE/HYSING-RESOLVED-WEIGHTED-FRAME.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/5196608946ad643d17139edbc2dd31190aa9c578/docs/HYSING-RESOLVED-WEIGHTED-FRAME.md)
- Turek–Hron FSI2：重放 35–45 s 窗口，逐步核对历史。在整体升力峰谷处，梯形积分下梁根、中段和梁尖对升力系数半幅的贡献分别为 57.181、48.062、26.850。整体半幅由均匀积分的 197.659 降到 160.759，仍远高于独立周期参考 4.684。[求解器归档](https://github.com/cxs503/TensorSPH/blob/6f2aac08c62c1f14b61e46a52aff09b4b7078018/docs/xval_fsi2/BEAM-STATIONS-45S.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/b4199f711e87b19c19a62a9d7209909a68e02b3a/docs/BEAM-STATIONS-45S.md)

### Hysing 静止圆泡与 DH36 方向拟合误差

- 每直径 24 格、两种圆心位置，采用加权坐标系。5 ms 末工况一和二最差相间压差误差分别为 0.03820、0.003061 Pa，参考值为 98、7.84 Pa。全窗口最大面速度分别为 0.13017、0.03121 mm/s。归档同时给出 8、16 格、对照坐标系和非 SI 单位下的全部结果。[求解器归档](https://github.com/cxs503/TensorFVM/blob/ed951eb5d046351e4cd403ad37d877be817035f1/docs/GAP-FVM-TWOPHASE/HYSING-WEIGHTED-FRAME-STATIC-CIRCLE.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/30a299aadde6a341908501b6c407b50d01281a30/docs/HYSING-WEIGHTED-FRAME-STATIC-CIRCLE.md)
- DH36 板：对相同 Bernstein 基底，增加按方向松弛值与可行压力间差距终止拟合的选项。狭长斑保留下界 1.875785 MPa，与独立运动学上界的相对区间 1.418%。方向优化与物理区间分别报告。[求解器归档](https://github.com/cxs503/TensorFEM/blob/f4e9a5cc0782dc9c3b33d8c74885c265799284ee/docs/DH36-ANGULAR-FIT-GAP.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/0079143fa40a0d1c0bb6f369c4ed65f6c5d1a3de/docs/DH36-ANGULAR-FIT-GAP.md)

### 同物理时刻的压差与当前梁面的压力积分

- Hysing 工况二，每直径 24 格，按相同物理时刻比较两种单位下的压力。以面片长度加权曲率供体后，瞬态去均值压差峰值从 82.9994 降至 2.06634 Pa，末态差从 19.7821 降至 0.02372 Pa。[求解器归档](https://github.com/cxs503/TensorFVM/blob/a3225cbe9e5467dda578398e5e2274501b231f8a/docs/GAP-FVM-TWOPHASE/HYSING-CURVATURE-PRESSURE-CLOCKS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/a31f2d65c835edf8c1a49d2ee6bb5762b20be64f/docs/HYSING-CURVATURE-PRESSURE-CLOCKS.md)
- FSI2 变形梁面采用当前线段和线性压力插值积分一致节点载荷。在两个 35 s 检查点上，以给定仿射压力作独立高斯积分，参考梁长法的合力偏差为 0.04873 和 0.00849 N/m；当前线段法均在 2×10⁻¹⁵ N/m 以内。同步核验力矩和虚功率，长期升力仍须耦合验证。[求解器归档](https://github.com/cxs503/TensorSPH/blob/a92950edfb0c4c4a2375fdbc812e7db2963f31c3/docs/xval_fsi2/DEFORMED-FACE-PRESSURE.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/08c74d8176b7d14f992f2ed2ac3c17a63c4e7187/docs/DEFORMED-FACE-PRESSURE.md)

### Hysing 工况二三秒端点的压力和面力分解

- 每直径 24 格，两套单位各自推进到三秒，再独立重复两次端点积分，核对相分数、速度分量和压力数组。固定同一份 SI 速度场，换入两份相分数分别推进 0.1 ms；已解析高度供体的去均值压力差峰值 18.1461 Pa，RMS 为 0.599761 Pa。[求解器归档](https://github.com/cxs503/TensorFVM/blob/b637f6c4b51e7a487f629ba2a66de2a9e6de4ab2/docs/GAP-FVM-TWOPHASE/HYSING-CURVATURE-STATE-REPLAY.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/b5766444400dbeb056aa8454c97869bc810ee453/docs/HYSING-CURVATURE-STATE-REPLAY.md)
- 三秒末的原始压差，逐行背景和相间系数合计仅解释约 0.69% 的方差，剩余约 99.31%。[求解器归档](https://github.com/cxs503/TensorFVM/blob/4ff17ce314ca0b3e417cdbaaf5befb51e070bf24/docs/GAP-FVM-TWOPHASE/HYSING-PRESSURE-CONTRAST-RESIDUAL.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/522f3ece14d33ac2f226360999b40243a82c9d43/docs/HYSING-PRESSURE-CONTRAST-RESIDUAL.md)
- 在既有相场上分解毛细力乘积差，面曲率项和相分数梯度项分别占力差的 101.54% 和 −1.54%。再对单步输运之后的面力进行交叉施加，面力来源和接收相场分别占去均值压力差的 100.52% 和 −0.52%。两者均为有符号协方差。[求解器归档](https://github.com/cxs503/TensorFVM/blob/1ce233efc318d22d81687c79d3b2e9c6f9537999/docs/GAP-FVM-TWOPHASE/HYSING-CAPILLARY-FORCE-FACTORS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/2d753f43977889cfc179e7de8fabcb8be877e22b/docs/HYSING-CAPILLARY-FORCE-FACTORS.md)；[求解器归档](https://github.com/cxs503/TensorFVM/blob/35a8ad9cecc4a98b8ab7dc70432ff0b18a19631f/docs/GAP-FVM-TWOPHASE/HYSING-CROSSED-FACE-LOADS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/9fc75f94d891fd03714bdb137f3c41a007c1cf9b/docs/HYSING-CROSSED-FACE-LOADS.md)
- 同一端点与供体规则下，使用面片加权坐标系后，单步压力差峰值为 1.87706 Pa，RMS 为 0.066258 Pa。须另测从静止起步的气泡外形、速度与全过程压差。[求解器归档](https://github.com/cxs503/TensorFVM/blob/d3566a24418dff659dff09a354839e406f4f1adb/docs/GAP-FVM-TWOPHASE/HYSING-WEIGHTED-FRAME-PRESSURE-REPLAY.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/ec4f4b2202dc2c8fd02adfec3e31b85eb7e925ca/docs/HYSING-WEIGHTED-FRAME-PRESSURE-REPLAY.md)

### 加权曲率坐标系的整段轨迹与梁面积分的短程响应

- Hysing 工况二采用已解析高度供体，每直径 16 格。从静止起步到 3 s，加权局部坐标系的速度 RMS 从 4.06200 降至 3.92136 mm/s，末态单位换算压差从 1.0712×10⁻⁴ 降至 4.5574×10⁻⁵ Pa，但裙部面积误差从 54.8491 增至 62.9154 cm²。8 格上速度和形状的变化方向相反。[求解器归档](https://github.com/cxs503/TensorFVM/blob/6cc7e942eb231500459126e84fe7dbac6d5d83be/docs/GAP-FVM-TWOPHASE/HYSING-WEIGHTED-FRAME-CASE2.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/e11d00e050fc4fccc626697e0ee4717be0102f5b/docs/HYSING-WEIGHTED-FRAME-CASE2.md)
- FSI2 从同一 35 s 状态推进 240 步，恢复参考梁长法时逐通道重现已归档历史。改用变形后侧面线段进行压力积分，0.2496 s 窗口内整体升力系数半幅由 113.948 升至 122.295。周期参考为 4.684；从静止起步的 45 s 验证另行推进。[求解器归档](https://github.com/cxs503/TensorSPH/blob/9ecd0ffe9abd84dd915e965b4aa070eab009f8cf/docs/xval_fsi2/DEFORMED-FACE-PRESSURE-WINDOW.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/fcd321232b46c814817e9d1204671c9e092721cc/docs/DEFORMED-FACE-PRESSURE-WINDOW.md)

### Hysing 曲率组合与跨网格裙部输运

- 在 15 组解析圆及椭圆上交叉验证两种供体权重和两种局部拟合坐标系。轴比 4、旋转 31°、128 格时，长度权重与加权坐标系组合的弧积分相对误差为 5.894%，相分数权重与加权坐标系为 6.446%。完整气泡工况单独考核。[求解器归档](https://github.com/cxs503/TensorFVM/blob/ec67e070b093da2af65e270b3f857f16f5f8da4b/docs/GAP-FVM-TWOPHASE/HYSING-LENGTH-WEIGHTED-FRAME.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/2f5253fd6d282cfc3303913f319316fedb23bcb3/docs/HYSING-LENGTH-WEIGHTED-FRAME.md)
- 从每直径 24 格加密至 32 格，0.625–0.6875 m 带的三秒气量在 Youngs 下从 18.258 降至近零，在 ELVIRA 下从 19.689 降至 1.894 cm²。两个方法的上边净输运变化分别贡献 −14.38 和 −20.27 cm²；三组独立轮廓给出 4.484–18.163 cm²。所有 13 带均用独立末态场积分核对，通量分量是求解器内部收支。[求解器归档](https://github.com/cxs503/TensorFVM/blob/40c52bca0756cb9f0a1a61a44ce8cf3d333b62b1/docs/GAP-FVM-TWOPHASE/HYSING-SKIRT-REFINEMENT-FLUX-BALANCE.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/b313ed41bb11cfcff50d8d58e4a34ac695905364/docs/HYSING-SKIRT-REFINEMENT-FLUX-BALANCE.md)

### 矩形网格的 PLIC 平面系数和斜输运

- Youngs 的物理梯度直接用于单位方格切面时，在 3:1 和 1:3 矩形网格上的解析斜线对照中最大右侧液相占比误差为 0.31333，物理法向最大角误差为 12.095°。修正重构坐标后，12 组算例的面占比误差均小于 2×10⁻¹⁶。[求解器归档](https://github.com/cxs503/TensorFVM/blob/132666be77be55cc1db73baf7bee34b289bcafe1/docs/GAP-FVM-TWOPHASE/PLIC-RECTANGULAR-CELL-COORDINATES.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/8f0843be82529314ac395570446e04cba2585d9e/docs/PLIC-RECTANGULAR-CELL-COORDINATES.md)
- 在 48 个网格比例、法向角、Courant 数符号及扫掠顺序组合中，按实际分裂步推进后用解析半平面积分逐格核对。Youngs 单元分数最大偏差 0.00558，ELVIRA、LVIRA 均低于 2×10⁻¹⁵。统计限定在远离边界的区域。[求解器归档](https://github.com/cxs503/TensorFVM/blob/0743009ac383151ce1068dcfd5ab7f9a85d181c6/docs/GAP-FVM-TWOPHASE/PLIC-OBLIQUE-RECTANGULAR-TRANSPORT.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/cc6063f21f3b6e30ab1956d53ec8be68a73a5ea5/docs/PLIC-OBLIQUE-RECTANGULAR-TRANSPORT.md)

### Hysing 组合加权与 DH36 屈服控制细分

- Hysing 工况二推进至 3 s，每直径 16 格时，以三个研究组平均速度为参照，长度加权供体与加权拟合坐标系组合使速度 RMS 误差由 4.06200 降至 3.92497 mm/s，末态裙部对称面积差由 54.84906 增至 62.95257 cm²。组合方案在两套单位下恢复到 SI 的末态最大压力差为 0.00001259 Pa。[求解器归档](https://github.com/cxs503/TensorFVM/blob/ab65cfaa8bea1141ebe36cc74cf082597f15015d/docs/GAP-FVM-TWOPHASE/HYSING-LENGTH-FRAME-CASE2.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/a823932138f7dab423582fe2c3884db877427ef0/docs/HYSING-LENGTH-FRAME-CASE2.md)
- DH36 板：将屈服控制子区域沿两个方向分别二分，保持同一连续弯矩场基底。狭长载荷斑的可行下界为 1.877051 MPa，与独立运动学上界的相对区间 1.351%。中央方斑保留既有较强下界。[求解器归档](https://github.com/cxs503/TensorFEM/blob/47303552348c4c987828b154879e53601933732d/docs/DH36-BISECTED-YIELD-CONTROLS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/8f726c993abc232421699d77ad6b6762446e375c/docs/DH36-BISECTED-YIELD-CONTROLS.md)

### Hysing 工况二的单位控制与薄气层输运

- 每直径 24 格，从静止推进到 3 s。固定长度单位 0.5 m、速度单位 0.7 m/s，把密度单位从 1000 改为 1 kg/m³，两组对照各自与 SI 的末态最大压力差均为 19.78206 Pa。固定密度单位 1000 kg/m³，单独改用 0.5 m/s，末态压差降至 5.68×10⁻¹⁴ Pa，速度和相分数差均为零。常规速度单位下的误差仍待解决。[求解器归档](https://github.com/cxs503/TensorFVM/blob/7710252f98ea06bb6d21f5ebd208362b6320cc82/docs/GAP-FVM-TWOPHASE/HYSING-CASE2-UNIT-FACTOR-CONTROLS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/d7b585252e880b4d6bbab37cba652808d64671cf/docs/HYSING-CASE2-UNIT-FACTOR-CONTROLS.md)
- 固定物理厚度、速度、终点时间和观测面积，加密矩形网格四倍后，4 mm 气层在两个倾角中的较大相对面积 L1 误差仍为 28.36%（ELVIRA），30 mm 气层则为 2.12×10⁻¹³%。该受控试验用于量化平移输运对薄层的影响。[求解器归档](https://github.com/cxs503/TensorFVM/blob/3f83e5e9a3792d97dc9b843ced897fe3aa050726/docs/GAP-FVM-TWOPHASE/PLIC-OBLIQUE-SHEET-REFINEMENT.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/e7f4ae07e3c6dbf92c58473fb31bf4f81fc1da7e/docs/PLIC-OBLIQUE-SHEET-REFINEMENT.md)

### 薄气层的初始矩与双界面输运

- 对 4 mm 薄气层提供精确初始面积与一阶矩，采用面积和矩估计方向，96 × 160 网格的相对面积 L1 误差最大为 8.49×10⁻¹⁵（无量纲）。[求解器归档](https://github.com/cxs503/TensorFVM/blob/eee39694f153295f1fddf93cf3d75f58eaf6ffa6/docs/GAP-FVM-TWOPHASE/PLIC-SHEET-MOMENT-REFINEMENT.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/607ebe2b93f333ba3a1b837e54fdc78bb4844a1b/docs/PLIC-SHEET-MOMENT-REFINEMENT.md)
- 若初始只提供 4 × 4 子单元的气相面积，用单平面 ELVIRA 恢复矩，在 48 × 80 输运网格上的较差倾角仍有 54.72% 的终态相对面积 L1 误差。[求解器归档](https://github.com/cxs503/TensorFVM/blob/90a7ffc6f50714a61a5f61b27fbae6f757ebeb18/docs/GAP-FVM-TWOPHASE/PLIC-SHEET-FRACTION-INITIALIZATION.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/4936b7468bdae8cb2a6c7702f8140d38cfc03062/docs/PLIC-SHEET-FRACTION-INITIALIZATION.md)
- 在同样面积数据上增加已知法向，以父单元总面积约束两条界面，并择取子单元面积残差最小的候选。48 × 80 网格上，4 × 4 子单元将误差降至 13.08%；2 × 2 子单元的误差则由 50.16% 增至 55.18%。[求解器归档](https://github.com/cxs503/TensorFVM/blob/25bb0ef7b8939204e76d18547da5b07af4a1071b/docs/GAP-FVM-TWOPHASE/PLIC-SHEET-BAND-INITIALIZATION.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/b357ce27cf9213aacf8d5afa7a43b3edb3e35480/docs/PLIC-SHEET-BAND-INITIALIZATION.md)

### Hysing 工况二独立裙部轮廓与 32 格耦合轨迹

- 人造薄气层的法向改由近似质心估计后，48 × 80 网格、每方向四个子单元，最大法向偏差为 1.79°，终态相对面积误差仍达 54.66%。[求解器归档](https://github.com/cxs503/TensorFVM/blob/92494a02ae7a8e14ce77ea7003afbff00e086ec9/docs/GAP-FVM-TWOPHASE/PLIC-SHEET-CENTROID-INITIALIZATION.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/5abb036f4017bf49396b64b7f8960f7ab75c0a17/docs/PLIC-SHEET-CENTROID-INITIALIZATION.md)
- 三组原始末态轮廓直接积分。每直径 24 格、每方向四个子单元时，子单元 ELVIRA 的裙部面积加权质心误差为 0.00365–0.06069 mm，按质心定向的父单元双界面为 0.85903–1.43693 mm。[求解器归档](https://github.com/cxs503/TensorFVM/blob/ebb7392ad8b7c8a4d4de95eba408bdc5be6f63bd/docs/GAP-FVM-TWOPHASE/HYSING-NESTED-SKIRT-MOMENTS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/5b8b7088eded5d59968e1dd91fb98c99b3320355/docs/HYSING-NESTED-SKIRT-MOMENTS.md)
- 固定向右 4 mm、向下 3 mm 的平移，24 格上三组轮廓的 ELVIRA 初始矩输运裙部面积误差为 0.74140–5.64783 cm²。保持观测网格不变，对 ELVIRA 直接在每方向加密四倍的网格输运，三组中最大误差从 10.72844 降至 0.51451 cm²。[求解器归档](https://github.com/cxs503/TensorFVM/blob/5cb7dcea8228e5f0b8bac4dd0d8a5da0abc698bc/docs/GAP-FVM-TWOPHASE/HYSING-SKIRT-INITIALIZED-TRANSLATION.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/d227b07945418715563b06cde703efc6ad4f782b/docs/HYSING-SKIRT-INITIALIZED-TRANSLATION.md) · [求解器归档](https://github.com/cxs503/TensorFVM/blob/53c0bb4655b2ef31dae9f8035ca360f4efe18f60/docs/GAP-FVM-TWOPHASE/HYSING-NESTED-SKIRT-TRANSPORT.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/0940e5319b34eda98dcea36be85bc9fa5a91b78b/docs/HYSING-NESTED-SKIRT-TRANSPORT.md)
- 从静止全程推进到 3 s 的 32 格 LVIRA，速度 RMS 误差为 2.37353 mm/s，裙部平均面积差为 37.72029 cm²。相对 24 格，前者增加 0.03606 mm/s，后者减小 8.62777 cm²。[求解器归档](https://github.com/cxs503/TensorFVM/blob/59989c51f6553d291d098e1cffea5d2806f55364/docs/GAP-FVM-TWOPHASE/HYSING-CASE2-RESOLVED-LVIRA-32.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/dc59788556c018de61a6ce29e3e32bd718ce4940/docs/HYSING-CASE2-RESOLVED-LVIRA-32.md)

### Hysing 圆度的观测误差与瞬态压力峰值

- 将原始末态多边形积分到相同网格，再用模拟的圆度算子测量。32 格 LVIRA 对 TP2D 的总圆度差 +0.140568，模拟与同网格参考差 −0.000202，而参考网格化与测量引入 +0.140770。对 FreeLIFE 的同网格差仍为 +0.051073。[求解器归档](https://github.com/cxs503/TensorFVM/blob/b775675f139d798fece72900b83edf4bb8fb4273/docs/GAP-FVM-TWOPHASE/HYSING-TRANSPORT-CIRCULARITY-BIAS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/405fc736c8d126c6aa604211b93a2c2c9e29dc9d/docs/HYSING-TRANSPORT-CIRCULARITY-BIAS.md)
- 两种单位轨迹从静止独立推进，在十二个 0.25 s 窗口内重现同一时刻的空间最大去均值压差。2.9503201 s 时该值为 82.99936 Pa。在同一 SI 速度场上换入插值相场，以 0.1 ms 单步重算，回退曲率坐标系从最近面片改为加权面片后，去均值压力 RMS 从 1.409886 降至 0.397956 Pa。[求解器归档](https://github.com/cxs503/TensorFVM/blob/79bb1744618f23f18b108cb49564b263672225da/docs/GAP-FVM-TWOPHASE/HYSING-PEAK-CURVATURE-REPLAY.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/c8b1c40f0a57e306919282e638795051c28d9458/docs/HYSING-PEAK-CURVATURE-REPLAY.md)

### PLIC 几何观测与纯相输运

- 32 格的三组原始末态轮廓，计入单元接缝后，ELVIRA 圆度相对多边形的偏差为 −0.052025、−0.035761、−0.069990（TP2D、FreeLIFE、MooNMD）。[求解器归档](https://github.com/cxs503/TensorFVM/blob/4b27a0f9f34b57ea31ceca6611e7cb80d61d2312/docs/GAP-FVM-TWOPHASE/HYSING-CASE2-PERIMETER-OBSERVERS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/da9c0a27b0f5d8934ab37d38c566fd78f3161354/docs/HYSING-CASE2-PERIMETER-OBSERVERS.md)
- 32 格 LVIRA 模拟场只在观测副本中清除不超过 10⁻¹² 的微量相，改变 7497 个单元，面积变化绝对值和 1.28×10⁻¹⁰ cm²；含接缝 ELVIRA 圆度由 0.007208 变为 0.698158。[求解器归档](https://github.com/cxs503/TensorFVM/blob/86516ba984d54060c381efb86c3abd095a95c6cb/docs/GAP-FVM-TWOPHASE/HYSING-MATCHED-PLIC-CIRCULARITY.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/cf1b1f84eb3ea1c17191fc35ec4b86a2d4ebd4e8/docs/HYSING-MATCHED-PLIC-CIRCULARITY.md)
- 增加可选的互补面通量计算。在法向速度为零的液气分隔线两侧施加旋流，32 × 32 网格推进 40 步，原计算最多有 147 个单元偏离纯相，互补计算在两种扫掠方向和三种界面法向下均为 0 个。[求解器归档](https://github.com/cxs503/TensorFVM/blob/795584d4114d092fdf298e961f6ec10f0feddcb9/docs/GAP-FVM-TWOPHASE/PLIC-STATIONARY-PHASE-PARTITION.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/fc1c05660df8b8bc177dd0f26c8c9a84e284927a/docs/PLIC-STATIONARY-PHASE-PARTITION.md)

### 互补通量在 8 格 Hysing 耦合轨迹中的表现

- 互补通量下，上升速度 RMS 由 16.407492 升至 16.415560 mm/s，裙部平均对称面积差由 176.932611 升至 176.994384 cm²，两套单位独立推进后的末态最大压差由 0.00000208 升至 0.048691 Pa。维持可选模式。[求解器归档](https://github.com/cxs503/TensorFVM/blob/f3f67a9cdddfcec887a9f5ca1cf68564f1ea14b3/docs/GAP-FVM-TWOPHASE/HYSING-COMPLEMENTARY-SPLIT-8.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/d95349b03ecd0058bc2a75b94b85c25b53240b27/docs/HYSING-COMPLEMENTARY-SPLIT-8.md)
- 每个 0.25 s 窗口采样一个单步，恢复相同相场、面速度、原时间步与下一扫掠方向。原更新和互补更新的最大去均值压差分别为 3.1636e-11 和 3.4167e-11 Pa，末态微量相单元数分别为 404 和 20。[求解器归档](https://github.com/cxs503/TensorFVM/blob/7daf0feed3e81b34ad4d9d47cd95aa860bfc4cc5/docs/GAP-FVM-TWOPHASE/HYSING-COMPLEMENTARY-COMMON-STEP.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/f67a305a7167cf4f924b4182eccfc2d00747071d/docs/HYSING-COMPLEMENTARY-COMMON-STEP.md)

### Hysing 界面长度加权的网格对照与 DH36 钢板可行下界

- Hysing 工况二从静止起算到 3 s。每直径 24 格加密到 32 格，三组独立轮廓的平均裙部面积误差从 59.23241 降至 37.61764 cm²，速度 RMS 误差从 2.25477 升至 2.31327 mm/s。分别用两套单位独立推进后，末态最大压差从 0.02372127 增至 126.181 Pa；32 格的单位一致性仍待验收。[求解器归档](https://github.com/cxs503/TensorFVM/blob/65455ec2f224e6252344a471d79252243cf28a4f/docs/GAP-FVM-TWOPHASE/HYSING-FACET-LENGTH-GRID-32.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/e545f6d3180d9fcc9bc8ee0440a3ee6c825de3a6/docs/HYSING-FACET-LENGTH-GRID-32.md)
- DH36 简支板长宽为 2 m × 1 m、厚 20 mm。在中央 0.5 m × 0.5 m 载荷斑上，用已有平衡弯矩场初始化方向约束，复核虚功和屈服后，静力下界达到 1.959638 MPa，运动学上界为 2.048945 MPa，区间宽度占上界的 4.3586%。[求解器归档](https://github.com/cxs503/TensorFEM/blob/b9d26d14fe846499ea7ac315ff7fc14faacd0c90/docs/DH36-SEEDED-YIELD-REFINEMENT.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/a84021913a6a30745e20a0bf26d37af3eaf2134d/docs/DH36-SEEDED-YIELD-REFINEMENT.md)

### 物理步长重放与 DH36 自平衡势函数扩展

- Hysing 工况二每直径 8 格，从静止重放 SI 轨迹的每个物理步长。原更新末态最大压差为 6.44×10⁻⁷ Pa，互补通量为 1.802 Pa。互补通量重放时最大步长比为 1.001817。下一项比较双方稳定步长的最小值及其半步。[求解器归档](https://github.com/cxs503/TensorFVM/blob/a2702ac3b76c9989b0e562a1b6a451dfdd4cfaa3/docs/GAP-FVM-TWOPHASE/HYSING-COMPLEMENTARY-MATCHED-CLOCK.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/4eea3c66bc5599665fbebd242bd636166e4529df/docs/HYSING-COMPLEMENTARY-MATCHED-CLOCK.md)
- 对四个 DH36 板工况向原有平衡场增加载荷斑内及支座方向的势函数；在相同方向优化预算下，四个保留下界均未提高。中央方形斑的承载区间仍为 1.959638–2.048945 MPa。[求解器归档](https://github.com/cxs503/TensorFEM/blob/00040234f8a9522c48d3ad9c956803fe6ebddadd/docs/DH36-ENRICHED-POTENTIAL-CORES.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/8de0b2757dd7c111b5e7095681c67fb1fab4b13b/docs/DH36-ENRICHED-POTENTIAL-CORES.md)

### 薄层实际扫掠面积与钢板载荷边界贴合网格

- 64 个解析薄层面通量对照涵盖两个方向、四个步长和四种气层厚度。双相直接积分对所有样本均恢复了解析矩形面积的浮点参考值；耦合上升气泡仍须独立验证。[求解器归档](https://github.com/cxs503/TensorFVM/blob/f14938f8f12133289d9b0142c59107b883ef8a49/docs/GAP-FVM-TWOPHASE/PLIC-DIRECT-THIN-PHASE-FLUX.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/560351f21dce9ad3f503f000ecbddb4a76daac0e/docs/PLIC-DIRECT-THIN-PHASE-FLUX.md)
- 同时贴合载荷斑边界和屋脊的运动学机制：局部载荷两组均从 74 个三角形加密至 2664 个。带 0.5 m 方形斑的承载上界仍为 2.048945 MPa，1 m × 0.25 m 条带仍为 1.902763 MPa。[求解器归档](https://github.com/cxs503/TensorFEM/blob/eb3e12223f42a92745cfb147d7131dc6b60b0e39/docs/DH36-PATCH-FITTED-RIDGE.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/d789f3179f7e036fb1c2fe2586b1ca0c66127c3b/docs/DH36-PATCH-FITTED-RIDGE.md)

### Hysing 工况二：24 格 LVIRA 库存与 8 格双相直接积分

- 24 格在 y = 0.625–0.6875 m 条带的气相面积为 Youngs 18.2578、ELVIRA 19.6887、LVIRA 16.1431 cm²，三个外部轮廓的范围为 4.4843–18.1635 cm²。13 个条带逐窗通量积分的末态最大库存残差低于 4×10⁻¹⁶ m²。[求解器归档](https://github.com/cxs503/TensorFVM/blob/c7f586767448f2192d9edb9fc9e6617de534adf2/docs/GAP-FVM-TWOPHASE/HYSING-METHOD-BAND-INVENTORIES-24.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/d1d50c8cc6f7d5141161c5d713a48847c82b44e5/docs/HYSING-METHOD-BAND-INVENTORIES-24.md)
- 每直径 8 格的双相直接积分将末态微量相单元从 20 降至 2 个；对独立轨迹的上升速度和轮廓评分在六位小数上与原互补通量一致，两套单位的末态最大压差从 0.048691 升至 0.545904 Pa。继续作为可选模式。[求解器归档](https://github.com/cxs503/TensorFVM/blob/fe5f849c5008e8c1435032a2894ea98f07190a59/docs/GAP-FVM-TWOPHASE/HYSING-DIRECT-PHASE-FLUX-8.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/725e94fedd94af9e2960a0964e1186d4602692ba/docs/HYSING-DIRECT-PHASE-FLUX-8.md)

### 共同稳定步长和静止圆泡压力尺度

- Hysing 工况二每直径 8 格，SI 和换算单位在每步取各自稳定步长的较小值。互补通量用完整步长推进的末态最大压差为 1.82185 Pa，使用半步降至 1.20343×10⁻⁶ Pa；原更新由 1.03230×10⁻⁶ 变为 1.62424×10⁻⁶ Pa。[求解器归档](https://github.com/cxs503/TensorFVM/blob/d3d915c961a82ab48871a4ae9b398738ed67ceb5/docs/GAP-FVM-TWOPHASE/HYSING-JOINT-STABLE-CLOCK.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/c374f73ac3726571467a191cf6e916900a3bf690/docs/HYSING-JOINT-STABLE-CLOCK.md)
- 同一长度加权曲率在关闭重力的静止圆泡上测试，解析气液压力跳跃为 7.84 Pa。每直径 32 格的两种圆心位置在 0.005 s 的跳跃误差均低于 0.015%；该短时平均跳跃需与完整上升气泡的单元压力差区分。[求解器归档](https://github.com/cxs503/TensorFVM/blob/f7bb4ea5e61381c095843ae55d61d1156b904894/docs/GAP-FVM-TWOPHASE/HYSING-LENGTH-STATIC-UNITS-24-32.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/fad69ddf1d064cebecd62a45b8f3bf5970fc4cfb/docs/HYSING-LENGTH-STATIC-UNITS-24-32.md)

### Hysing 驱动压力尺度与局部加权坐标系在 24 格的误差

- 两个标准工况各用三套单位运行 RT0 公共入口。以 SI 独立复核液相惯性压强、全液柱压差、一个直径的浮力压强和初始二维毛细跳跃，最大相对误差为 2.23×10⁻¹⁶ 以内。工况二对应 490、1960、489.51 和 7.84 Pa。[求解器归档](https://github.com/cxs503/TensorFVM/blob/61ff4889b46c327d0ef91f1743b53add50804a6f/docs/GAP-FVM-TWOPHASE/HYSING-PHYSICAL-PRESSURE-SCALES.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/f4ed85c730fb4a862377d0450800dfb3c753f1d5/docs/HYSING-PHYSICAL-PRESSURE-SCALES.md)
- 每直径 24 格，曲率拟合由最近界面片段改用加权坐标系后，裙部平均对称面积差由 56.98719 降至 44.88753 cm²，两套单位末态最大压差从 19.78206 降至 0.1284012 Pa；速度 RMS 从 2.16879 变为 2.20037 mm/s。32 格独立复算已启动。[求解器归档](https://github.com/cxs503/TensorFVM/blob/d1ab1c8282b63d34513467570ca80409058f665a/docs/GAP-FVM-TWOPHASE/HYSING-WEIGHTED-FRAME-CASE2-24.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/e5f2b11e69d21e14ef2b420ae76f4382cbe45c6d/docs/HYSING-WEIGHTED-FRAME-CASE2-24.md)

### Hysing 去均值压力峰值与钢板载荷分量

- 24 格的 12 个峰值按 SI 物理时钟重放，在固定 0.1 ms 预测步中分别替换相场与速度。最近面片方法在 2.7122 s 的速度协方差份额约 104.56%，2.9503 s 的相场份额约 100.40%；其余分量的反向贡献允许单项超过 100%。[求解器归档](https://github.com/cxs503/TensorFVM/blob/ce01579b650eb581a8ce5f5d47804f968c148d85/docs/GAP-FVM-TWOPHASE/HYSING-PEAK-STATE-DECOMPOSITION.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/caaac956202451120e2eea74c16c76fb595d23ef/docs/HYSING-PEAK-STATE-DECOMPOSITION.md)
- 针对同一矩形载荷的两个条带和扭矩分量放开非负约束；在相同屈服控制与拟合预算下四组保留下界均未提高。下一项增加两个法向弯矩之间的自平衡再分配。[求解器归档](https://github.com/cxs503/TensorFEM/blob/f7d1a33b1c787603c8d9150cfd60da4244e02806/docs/DH36-SIGNED-LOAD-COMPONENTS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/0fc790397f253f4b490ee7ed45e7f4435e915722/docs/DH36-SIGNED-LOAD-COMPONENTS.md)

### Hysing 独立时间步加密与钢板法向弯矩再分配

- 8 格工况二两套单位独立取半步，互补通量和双相直接积分的末态最大压差分别降至 8.1632×10⁻⁷、1.9852×10⁻⁷ Pa；速度 RMS 均升至约 16.7931 mm/s，裙部面积误差均升至约 179.041 cm²。[求解器归档](https://github.com/cxs503/TensorFVM/blob/94c43a252c05bf6eca379476f0c27494e1f100ec/docs/GAP-FVM-TWOPHASE/HYSING-INDEPENDENT-HALF-STEP-8.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/435cf17c75b7b1314fc9ce7c864caec0cc50f89c/docs/HYSING-INDEPENDENT-HALF-STEP-8.md)
- DH36 板的法向弯矩新增 (Fyy,−Fxx) 自平衡组合。全板受压的 2 m × 1 m 矩形下界从 0.523880 提高到 0.524118 MPa，与运动学上界 0.529146 MPa 的剩余区间为 0.9503%；中央方形斑的区间仍为 4.3586%。[求解器归档](https://github.com/cxs503/TensorFEM/blob/9cf36be8ea888aba0990fde63def5e24c58f1465/docs/DH36-NORMAL-MOMENT-REDISTRIBUTION.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/fc7f82ec01259f076c238562b61648fc609fd715/docs/DH36-NORMAL-MOMENT-REDISTRIBUTION.md)

### Hysing 工况二每直径 48 格的界面与上升速度

- 32→48 格时，Youngs 和 ELVIRA 的速度均方根误差分别从 2.30681、2.37634 上升至 2.53746、2.47104 mm/s。裙部对称面积差则分别降至 33.26455、33.79556 cm²。 [求解器归档](https://github.com/cxs503/TensorFVM/blob/28a73db330c72c9d77d9fd6eb568b3a03e554cc5/docs/GAP-FVM-TWOPHASE/HYSING-CASE2-TRANSPORT-48.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/a8607170f600cfa019f630e40d3f9ad40593e564/docs/HYSING-CASE2-TRANSPORT-48.md)
- 在 0.625–0.6875 m 条带，48 格 Youngs 和 ELVIRA 的末态气体面积分别为 0.01783 和 0.00000 cm²，三组独立轮廓的范围是 4.48427–18.16348 cm²。 [求解器归档](https://github.com/cxs503/TensorFVM/blob/8ef83c29adcdbd794ab6ec3aff93c2f7ead869b7/docs/GAP-FVM-TWOPHASE/HYSING-SKIRT-BAND-FOUR-GRIDS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/b83daec0563571277580f205ce142af6b2832677/docs/HYSING-SKIRT-BAND-FOUR-GRIDS.md)
- 以 TP2D 为参照，Youngs 的 23.3946 cm² 面积差中，23.3560 cm² 来自逐行气体面积差异。 [求解器归档](https://github.com/cxs503/TensorFVM/blob/bf8e188869d478932ebee35513bbe45bec3706d4/docs/GAP-FVM-TWOPHASE/HYSING-CASE2-TRANSPORT-SKIRT-PLACEMENT-48.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/5a44da256ba5712c2ba7d4cc17ae255ecd07bc23/docs/HYSING-CASE2-TRANSPORT-SKIRT-PLACEMENT-48.md)
- 48 格两种方法的最大分窗速度误差均位于 1.5–2.25 s，分别为 3.89292 和 3.76272 mm/s。两种方法的第二峰时刻均落在三组参考的区间内，峰值速度均低于参考下限。 [求解器归档](https://github.com/cxs503/TensorFVM/blob/0667d1560785b2e9d96a69c64a60ac7d53d60fb1/docs/GAP-FVM-TWOPHASE/HYSING-SPEED-WINDOWS-32-48.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/f8bfa14d2744dac980a9e1ba2008d84819eba79e/docs/HYSING-SPEED-WINDOWS-32-48.md)
- 在共同时间区间 0.01–3 s，质心位移减去上升速度积分的残差随网格加密下降。48 格 Youngs 为 +0.419994 mm，ELVIRA 为 +0.347448 mm。 [求解器归档](https://github.com/cxs503/TensorFVM/blob/a11a0acf556522c254d14afa572640238a5e0e45/docs/GAP-FVM-TWOPHASE/HYSING-CENTROID-SPEED-BUDGET-48.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/e5fe71428ff2861c9b5248457fc9372cf91142fd/docs/HYSING-CENTROID-SPEED-BUDGET-48.md)

### 气泡初始时间步与末段平均速度

- 两个标准工况各在每直径 8、16、32 格和三套单位下从静止计算首步。独立应变能矩阵给出的黏性频谱与求解器应力散度的最大相对模态残差为 7.17×10⁻¹²。在这三档网格上，工况一受毛细波限制，工况二受黏性限制。32 格工况二实际首步为 0.280866 ms，冻结黏性算子的显式 Euler 上限为 0.306123 ms。[求解器归档](https://github.com/cxs503/TensorFVM/blob/29758e60e922f0d4bfaccaf1f4c508bf1bdc4850/docs/GAP-FVM-TWOPHASE/HYSING-INITIAL-STRESS-SPECTRUM.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/6d45e9a6ebd68753df829bd9952d9f8e954b3b11/docs/HYSING-INITIAL-STRESS-SPECTRUM.md)
- 使用 48 格完整水槽的原始轨迹，与相同时段的三组独立参考分别对照。在 2.25–3 s 内，Youngs 气相速度相对 TP2D 低 2.1262 mm/s，而质心位移给出的平均速度高 1.3638 mm/s。[求解器归档](https://github.com/cxs503/TensorFVM/blob/8c46695d081c852c1a993b79ad691f001488f027/docs/GAP-FVM-TWOPHASE/HYSING-TERMINAL-WINDOW-SPEEDS-48.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/0111106af87124290664893e490f55f85f9010d4/docs/HYSING-TERMINAL-WINDOW-SPEEDS-48.md)

### Hysing 工况二变形气泡的黏性约束与裙部条带排空

- 独立能量矩阵给出的 48 格 Youngs 黏性稳定上限从初态的 0.135815 ms 变为末态的 0.135865 ms，原黏性候选步长从 0.124453 ms 降至 0.113547 ms。[求解器归档](https://github.com/cxs503/TensorFVM/blob/e4c5583b6c29580c6badc1c15c55df9154f69ca5/docs/GAP-FVM-TWOPHASE/HYSING-TERMINAL-STRESS-SPECTRUM.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/facc93873bd1f9f608c111a50a9cd9dfe329bfec/docs/HYSING-TERMINAL-STRESS-SPECTRUM.md)
- 四次正对角缩放把上述末态候选提高到 0.135583 ms。对 16 格动态起步算例，覆盖 0.1 s 观测的步数从 91 降至 83，针对三组参考、四个等权样本时刻的速度 RMS 从 0.749487 变为 0.750558 mm/s。8、16 格完整三秒算例已启动。[求解器归档](https://github.com/cxs503/TensorFVM/blob/a464f2db770bb577d995bd2a390dd4dd7d3ccffd/docs/GAP-FVM-TWOPHASE/HYSING-SCALED-VISCOUS-BOUND.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/497a6715c1bd58e1937bbc315c5dc6490642f57a/docs/HYSING-SCALED-VISCOUS-BOUND.md)
- LVIRA 的 0.625–0.6875 m 裙部条带在 24 格末态保有 16.14311 cm² 气体。32 格在 2.25 s 仍有 4.08480 cm²，到 2.5 s 已排空，保持到终点；该窗口底面和顶面净向上面积通量分别为 −4.55948 和 −0.47468 cm²。三组独立终态参考范围为 4.48427–18.16348 cm²。[求解器归档](https://github.com/cxs503/TensorFVM/blob/70c074ccd20ff349f76595b0c8211d2c491f711b/docs/GAP-FVM-TWOPHASE/HYSING-LVIRA-SKIRT-TRANSFER-24-32.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/1a5db3f1376378852f942007072588e5e186f8b6/docs/HYSING-LVIRA-SKIRT-TRANSFER-24-32.md)

### 放宽黏性步长后的三秒气泡速度与形状

- 四次正对角缩放下，每直径 8 格的接受步数从 767 降到 665，整段速度相对三组均值的 RMS 从 16.40749 降到 16.20277 mm/s。16 格的步数从 3005 降到 2599，速度 RMS 从 4.06200 升到 4.09079 mm/s，裙部平均对称面积差从 54.84906 升到 59.20770 cm²。固定总面积后的空间位置误差从 18.94071 升到 23.29208 cm²，解释了面积差增量中的 4.35137 cm²。两套单位的压力场正在独立复算。[求解器归档](https://github.com/cxs503/TensorFVM/blob/a063fafde80916904595bf6b3c08d3d9c8d0e796/docs/GAP-FVM-TWOPHASE/HYSING-SCALED-VISCOUS-THREE-SECONDS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/db609930fa8c3b5cc3ec8e210c967a6bf921b3ab/docs/HYSING-SCALED-VISCOUS-THREE-SECONDS.md)

### Hysing 工况二每直径 24 格的互补通量

- 在液相占优单元直接用气相通量求差，末态残留微量相的单元数（相分数大于零且不超过 10⁻¹²）由 4206 降到 229。独立 SI 与气泡单位三秒末态最大压差由 19.78206 降到 0.523064 Pa，去均值 RMS 为 0.044975 Pa。对三组独立参考的速度 RMS 由 2.168785 变为 2.168696 mm/s，裙部对称面积差由 56.98719 变为 56.98115 cm²。每直径 32 格的互补通量复算已启动。[求解器归档](https://github.com/cxs503/TensorFVM/blob/2a4fed819e4c3a3a335849c5d02f83ace1358f1b/docs/GAP-FVM-TWOPHASE/HYSING-COMPLEMENTARY-SPLIT-24.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/0f5e26102b96a4d20f90f0a6dca12d39316e692b/docs/HYSING-COMPLEMENTARY-SPLIT-24.md)

### JBC 模型尺度与设计吃水参考

船型清单与文献表格明确给出 1:40。此前从几何推算的约 39.73 仅作历史诊断。模型宽度 1.125 m、吃水 0.4125 m 与表值一致，模型排水体积 2.7870296875 m³ 与表值相差 29.7 mL。历史重建低估 18.27710%，当前设计水线几何的 1% 门槛仍待原始 IGES 复验。[求解器归档](https://github.com/cxs503/TensorCAD/blob/3b3989545fca358d7a27d86195618076589235d3/docs/benchmarks/jbc-design-scale/README.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/c8dfb4ca2676845f421f927358ef3b296701d050/docs/JBC-DESIGN-MODEL-REFERENCE.md)

重新生成 JBC 船型配置时现已从文献明确给出的 280/7 m 读取比例 40。将历史水下几何从 39.728496 等比放大至 40，仅能解释 1.68696 个百分点的排水误差，余差为 −16.59015%。固定吃水处重新截取水下体积仍待原始文件。[求解器复算](https://github.com/cxs503/TensorCAD/blob/585b001430c2b26e8e2682fac0801054dfe2ebe2/docs/benchmarks/jbc-design-scale/README.md) · [中文练习](https://github.com/cxs503/TensorAcademy/blob/9297f914280d798c57e070a9309c7532e415b3b2/docs/JBC-DESIGN-MODEL-REFERENCE.md)

### Hysing 工况二的 SI 步长估计

在每直径 8 格的独立三秒积分中，以 SI 估计步长后，四次黏性迭代的去均值最大压差由 2.15669×10⁻⁵ 降为 5.80777×10⁻⁶ Pa；零次迭代则由 2.07960×10⁻⁶ 增至 1.15730×10⁻³ Pa。暂保留可选开关，默认设置沿用原有估计。[求解器归档](https://github.com/cxs503/TensorFVM/blob/3675d42f9e297c849a84ff95a7d80e1986c9dc7e/docs/GAP-FVM-TWOPHASE/HYSING-SI-STEP-ESTIMATOR.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/73af95e422b6e67bea5b78da4563fbd4bcbf2ee4/docs/HYSING-SI-STEP-ESTIMATOR.md)

### 重新生成 ONRT 清单与 Hysing 工况二峰值接受步

按匹配的原始 ONRT IGES 重新生成船型清单，恢复 154 m/文件单位、零水线及两张水下侧壳，实测浸深 5.512723 m。粗网格排水体积 8602.3631 m³，对 NMRI 与 SIMMAN 分别高 3.64917% 和 1.12100%，仍需降低体积误差。[求解器归档](https://github.com/cxs503/TensorCAD/blob/58da89243d8ad9b760e10340d005c00e2fdab8b6/docs/benchmarks/onrt-mixed-patches/GENERATED-FRAME.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/12e51a5455cff04efa32cc16406ddf4c38b3e5b9/docs/ONRT-GENERATED-FRAME.md)

Hysing 工况二每直径 24 格的十二个单位压差峰值中，逐位重现了连续轨迹的下一接受步。2.95032 s 的步长为 0.443253 ms，替换两套单位间的相场与速度后，去均值联合压差 RMS 为 0.506708 Pa，相场协方差份额 98.738%。2.71220 s 则以速度扰动为主。下一轮分开控制步长与扫掠次序。[求解器归档](https://github.com/cxs503/TensorFVM/blob/3b4fa4906612ae65848e37c381f94e5778390aa1/docs/GAP-FVM-TWOPHASE/HYSING-ACCEPTED-PEAK-PRESSURE.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/f8bf784f54026c006f6c22060103e5ee68269c88/docs/HYSING-ACCEPTED-PEAK-PRESSURE.md)

### 黏性步长缩放与单位压力误差的网格依赖

- Hysing 工况二，使用两套单位独立选步。0.1 s 的全部 8、16 格配对，去均值最大压差均低于 5.6×10⁻¹¹ Pa。三秒末态，四次正对角缩放使每直径 8 格的最大压差由 2.07960×10⁻⁶ 升至 2.15669×10⁻⁵ Pa，16 格则从 1.07121×10⁻⁴ 降至 2.86006×10⁻⁵ Pa。两套单位的接受步数在各组内部一致。下一项核对实际轨迹中毛细与对流黏性约束各自主导的步数和时长。[求解器归档](https://github.com/cxs503/TensorFVM/blob/313e27a41321c1d4baecbde6f5e57827b0a9c6bb/docs/GAP-FVM-TWOPHASE/HYSING-SCALED-VISCOUS-UNIT-CLOCKS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/9cf137fa71bb8d797833fe349bcee539a98f5ca5/docs/HYSING-SCALED-VISCOUS-UNIT-CLOCKS.md)

### LVIRA 气泡裙部的网格与末秒时间步复验

- Hysing 工况二采用 LVIRA 界面重构，末秒步长减半。在每直径 24、32 格上，三组公开轮廓的平均裙部面积对称差分别从 46.34805 变为 46.36004 cm²、从 37.72029 变为 37.71409 cm²。32 格接受步从 11886 增至 15896，对三组参考均值的速度 RMS 从 2.37353 降至 2.36451 mm/s。本组网格从 24 加密到 32 格的面积差变化超过 8.6 cm²，远大于固定网格上末秒时间步减半的变化。正在按高度区间核对相通量转移。[求解器归档](https://github.com/cxs503/TensorFVM/blob/f91237fade54b075a74d4090fab3cb9bb4c9e048/docs/GAP-FVM-TWOPHASE/HYSING-LVIRA-LAST-SECOND-STEP.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/62b390cfe8d39b25fd2eaaa235597de86e7c55f5/docs/HYSING-LVIRA-LAST-SECOND-STEP.md)

### 末秒时间步对两条气泡裙部轮廓的直接影响

- 对同一组 LVIRA 轨迹的气相多边形直接求交。每直径 24 格，按 Youngs 观察时原时间步与末秒半步长轮廓的对称差为 2.18126 cm²，对三参考的平均误差仅增加 0.01199 cm²；改按 LVIRA 观察，对称差为 1.83789 cm²，平均误差反而减少 0.14413 cm²。32 格两种观察得到的对称差分别为 0.99763、1.80294 cm²。后续形状结论要同时报告观察方法、两条轮廓间的变化和对参考的偏差。[求解器归档](https://github.com/cxs503/TensorFVM/blob/3f4df289925a06bb1c58fc13404d2165eaccdd91/docs/GAP-FVM-TWOPHASE/HYSING-LVIRA-PAIRED-OUTLINES.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/b1cad542fa79926007734e333e896f284c6ff060/docs/HYSING-LVIRA-PAIRED-OUTLINES.md)

### TP2D 卫星轮廓距离与窗口内气相含量

- 补齐 TP2D 等公开多边形从末点回到首点的闭合边，并对沿周长计算的结果重新复验。每直径 32 格、原步长的三秒 LVIRA 场，左右卫星到半分数等值线的弧长平均距离分别为 334.50、334.56 mm。同网格 TP2D 对照为 1.76、1.76 mm。末秒半步长后，左侧为 334.43 mm，右侧为 38.92 mm。[求解器归档](https://github.com/cxs503/TensorFVM/blob/140c6b0d90b06d770ebc6263630b004d54ea0678/docs/GAP-FVM-TWOPHASE/HYSING-SATELLITE-CONTOUR-DISTANCE.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/cf2b53239a751c2d99c403c63814048e8bc5a88b/docs/HYSING-SATELLITE-CONTOUR-DISTANCE.md)
- 将气相阈值降至 0.10，32 格原步长左侧距离为 20.61 mm。向外对齐整格的左侧窗口内有 2.4972 cm² 气相，对照为 11.0508 cm²。末秒半步长后两侧峰值分别为 0.4877 和 0.5879。[求解器归档](https://github.com/cxs503/TensorFVM/blob/140c6b0d90b06d770ebc6263630b004d54ea0678/docs/GAP-FVM-TWOPHASE/HYSING-SATELLITE-GAS-LEVELS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/cf2b53239a751c2d99c403c63814048e8bc5a88b/docs/HYSING-SATELLITE-GAS-LEVELS.md)
- 使用在两档网格上完全相同的物理矩形、统一按 Youngs 重建测量。48 格 Youngs 输运左、右窗口分别保留 0.770、0.461 cm²；ELVIRA 输运分别为 0.823、0.804 cm²。对 TP2D 卫星自身多边形的覆盖率四项均低于 0.001%，而同网格 TP2D 栅格化对照的覆盖率均超过 99%。48 格 LVIRA 独立轨迹仍在推进。[求解器归档](https://github.com/cxs503/TensorFVM/blob/b016f57019485b2ee98a3377487a37eabd0219d1/docs/GAP-FVM-TWOPHASE/HYSING-FIXED-SATELLITE-WINDOWS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/56d0e9b1ae1d295ebbe46d11a101bbdbd06a7368/docs/HYSING-FIXED-SATELLITE-WINDOWS.md)

### 气泡单位时钟和沿真实轨迹的稳定性约束

- 每直径 16 格的工况二，按 SI 估计步长，在零次正对角缩放时使最大去均值压力单位差从 1.07121×10⁻⁴ 变为 9.86880×10⁻⁵ Pa，四次缩放时则从 2.86006×10⁻⁵ 变为 2.87604×10⁻⁵ Pa。两套单位均独立推进至 3 s。[求解器归档](https://github.com/cxs503/TensorFVM/blob/17e9128907dec051adfe808ab0e4121b7789b143/docs/GAP-FVM-TWOPHASE/HYSING-SI-CLOCK-GRID-REFINEMENT.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/1a83d855f3eeddfb5e513150bf374a89d3d4f60a/docs/HYSING-SI-CLOCK-GRID-REFINEMENT.md)
- 对两种工况的 8、16 格三秒轨迹逐步复算毛细、对流与黏性候选。工况一在 8、16 格分别有 151、427 步，三秒均由毛细约束控制；工况二全程由对流与黏性的联合上界控制，16 格在四次正对角缩放后由 3005 步降为 2599 步。[求解器归档](https://github.com/cxs503/TensorFVM/blob/7ee43e14ce23e83aa24687b426905d8264cd54f3/docs/GAP-FVM-TWOPHASE/HYSING-TRAJECTORY-STEP-LIMITS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/7faabc7257476b8faf296cd368ede5eb6140bea0/docs/HYSING-TRAJECTORY-STEP-LIMITS.md)

### 三秒气泡轨迹的步长成本与卫星气相覆盖上界

- 每直径 8 格、四次黏性上界缩放。毛细步长已被联合稳定预算允许时提前结束缩放，工况一省去 604/604 次，工况二省去 0/2660 次。独立的完整迭代对照在每个接受步产生相同的相分数、面速度和压力。[求解器归档](https://github.com/cxs503/TensorFVM/blob/f77610d0335b2a4f12c17d77ac78bed7bf6516f8/docs/GAP-FVM-TWOPHASE/HYSING-CAPILLARY-BOUND-SHORTCUT.md) · [中文复算](https://github.com/cxs503/TensorAcademy/blob/2d487c8de060ef877f0810aa1120009bd67c71c7/docs/HYSING-CAPILLARY-BOUND-SHORTCUT.md)
- 在 TP2D 的左右卫星轮廓内按单元独立界定可覆盖面积。32 格时 ELVIRA 的左侧上界仅为 1.55553 cm²，参考为 11.05083 cm²。48 格时 Youngs 和 ELVIRA 的两侧上界均低于 1.4×10⁻¹³ cm²。后续沿固定窗口追踪气体何时离开，再检验输运改动能否把气体保留到三秒。[求解器归档](https://github.com/cxs503/TensorFVM/blob/9759b4da4e8890c327b567298ae1ae8614e723c3/docs/GAP-FVM-TWOPHASE/HYSING-SATELLITE-AREA-BOUNDS.md) · [中文复算](https://github.com/cxs503/TensorAcademy/blob/c67a89b9c02b2607b36f77e5eae15639cb4dab44/docs/HYSING-SATELLITE-AREA-BOUNDS.md)

### 区间峰值和三秒端点的压力步长响应

- 每直径 24 格，工况二 2.95032 s 的压力峰值起点。交叉使用原接受步长、0.1 ms 和两种扫掠次序。按原 yx 顺序，去均值联合响应从 0.50671 增至 1.40392 Pa，同一步长下改变顺序的差低于 0.00013 Pa。[数值归档](https://github.com/cxs503/TensorFVM/blob/fd2c3b45eca39a43e243252c3bd82a924392e9d1/docs/GAP-FVM-TWOPHASE/HYSING-PEAK-SWEEP-CLOCKS.md) · [中文案例](https://github.com/cxs503/TensorAcademy/blob/629ced128b95bfcff60a78ea84e7303d22195c40/docs/HYSING-PEAK-SWEEP-CLOCKS.md)
- 单独固定三秒末态的两份相场和同一 SI 速度。重算 0.05、0.1、0.2、0.4 ms 的单步并交叉施加输运后的毛细面力；总压差 RMS 从 0.61370 降为 0.51726 Pa，同时压力冲量 RMS 从 3.069×10⁻⁵ 增至 2.069×10⁻⁴ Pa·s。面力协方差份额介于 99.47% 和 100.63%。[数值归档](https://github.com/cxs503/TensorFVM/blob/765c91210846c303d1c4e7cf325f72ad02f31901/docs/GAP-FVM-TWOPHASE/HYSING-CROSSED-LOAD-STEP-RESPONSE.md) · [中文案例](https://github.com/cxs503/TensorAcademy/blob/6e584b079027cdb08961e388c742f4b6ed9d71d6/docs/HYSING-CROSSED-LOAD-STEP-RESPONSE.md)

### 按绝对体积分数残差选择界面法向

- 单个邻格体积分数扰动 0.20 时，中心格法向 RMS 角误差从 2.984° 降为 1.900°。0.05 扰动时 RMS 同样降低，但最大角误差从 1.397° 增至 1.584°。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/f19307f10ecc809e2072705729cce8a9309afd52/docs/GAP-FVM-TWOPHASE/ELVIRA-SINGLE-NEIGHBOUR-RESIDUAL.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/36f323f1bfd6ca49b7359e40f599034c24edf064/docs/ELVIRA-SINGLE-NEIGHBOUR-RESIDUAL.md)
- Hysing 工况二，每直径 16 格，三秒物理时间。绝对残差使速度 RMS 从 4.0952 变为 4.4699 mm/s，三组参考平均裙部面积差从 58.8597 变为 70.0367 cm²，独立两套单位的去均值最大压差从 0.000373526 变为 2.69938e-05 Pa。细网格的速度、轮廓和气体库存需独立验收。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/07499763c2a959640b790868ca64d808e7f9b807/docs/GAP-FVM-TWOPHASE/HYSING-CASE2-ELVIRA-RESIDUAL.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/e9e00926d99a30a8833445103600a2b787884572/docs/HYSING-CASE2-ELVIRA-RESIDUAL.md)

### 气泡后期变形与细网格压力差

- 工况二每直径 16 格。分别固定 ELVIRA 的两种起步方法，只把 1 s 之后的平方残差改为绝对残差，三秒末态相对三组参考的裙部面积差分别增加 10.45 和 11.34 cm²；只更换起步方法的影响绝对值均小于 0.73 cm²。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/98fccb4d570ce32213faeabde2c4dbf7753b506d/docs/GAP-FVM-TWOPHASE/HYSING-EARLY-LATE-ELVIRA-RESIDUAL.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/7fe0a2c575ad2352e91e2ce775f710aadb807268/docs/HYSING-EARLY-LATE-ELVIRA-RESIDUAL.md)
- 每直径 32 格、长度加权曲率、两套独立单位时钟。2.00004 s 对应步的最大去均值压差为 0.001734 Pa，2.25011 s 为 1.83432 Pa，3 s 时两条时钟对齐，最大差为 126.181 Pa（压力参考量 490 Pa）。末态平方误差的 52.06% 位于两套单位都判为纯液的单元。下一步重放实际接受步，分别替换相分数、速度和物理步长，量化各项对观测压差的贡献。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/4fad68e3d076f9562ca68fb48fcbd7a7cb87353a/docs/GAP-FVM-TWOPHASE/HYSING-LENGTH-UNIT-WINDOWS-32.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/29a804e74e99b0cf1a9b287b85794b175d05170e/docs/HYSING-LENGTH-UNIT-WINDOWS-32.md)

### 细网格单位误差与守恒初值扰动对照

- 32 格工况二以线段长度替代混合体积分数权重，裙部面积差从 38.16487 降至 37.61764 cm²。两独立单位轨迹的去均值最大压差从 257.887 降至 126.181 Pa，最大速度差从 0.09227 升至 0.28917 m/s。压力参考量为 490 Pa。[工况与回归](https://github.com/cxs503/TensorFVM/blob/d7dd5ba4c64a2e807382e466732d4f28ae12122b/docs/GAP-FVM-TWOPHASE/HYSING-CASE2-CURVATURE-WEIGHTS-32.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/e5dea570996ff90083ec58d44d836048497c696f/docs/HYSING-CASE2-CURVATURE-WEIGHTS-32.md)
- 同 SI 初值仅四格变化一个浮点间距，保持逐行、逐列的气相库存不变。每直径 8 格的三秒最大去均值压差为 2.43981e-06 Pa，同网格跨单位对照为 2.0796e-06 Pa。每直径 16 格的三秒最大去均值压差为 0.000112589 Pa，同网格跨单位对照为 0.000107121 Pa。使用相同的四格扰动在 32 格上复核两种曲率加权。[工况与回归](https://github.com/cxs503/TensorFVM/blob/ea8ded69846b1f03e4159f97ff1d8e91cd0f6c0a/docs/GAP-FVM-TWOPHASE/HYSING-BALANCED-PHASE-ULP-8-16.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/509ca1df74d3f5b856ac59bca6e4a984b8ce1f0f/docs/HYSING-BALANCED-PHASE-ULP-8-16.md)

### JBC 在设计吃水下的型值覆盖

独立公开型值在 280 m 两垂线之间给出 41 个站位。用 45 m 型宽约束 41 个龙骨半宽和尾垂线上另 15 个缺测半宽，16.5 m 吃水的双线性插值体积为 177,908.05 至 185,054.61 m³。龙骨缺测贡献区间宽度 5,197.50 m³，尾站另贡献 1,949.06 m³。相对全船参考 178,369.9 m³，两个端点偏差为 −0.259% 和 +3.748%。优先补齐龙骨与尾站，并用原始 IGES 验证垂线外几何、裁剪和 1% 全船体积门槛。[工况与独立积分](https://github.com/cxs503/TensorCAD/blob/d79169c71a563a61cba02096399f62adf87924d3/docs/benchmarks/jbc-design-scale/OFFSET-COVERAGE.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/9bababfeffb2390cf46ef8807a9ba00a730458e8/docs/JBC-OFFSET-COVERAGE.md)

### 弹性梁自由端面的压力贡献

在两份 35 s 变形梁检查点及直梁上，用外侧粒子重构解析端面压力，节点载荷对独立 Gauss 积分的误差均低于 3.2×10⁻¹⁷ N/m。在同一 35 s 检查点分别重放 240 步，增加自由端面压力后整体升力系数半幅从 122.29502 变为 104.33316。该窗口长 0.2496 s，下一项为恢复独立短窗后完整比较 35–45 s 的升力、梁尖半幅与周期性。[TensorSPH](https://github.com/cxs503/TensorSPH/blob/4113d5b78cf761030b06ad4728dadd2ca4a6dc81/docs/xval_fsi2/EXPOSED-TIP-PRESSURE.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/4b6a5b61dea3851486ad5a9847333590d5aee60f/docs/EXPOSED-TIP-PRESSURE.md)

### Hysing 局部曲率、条带排空与离散元负载核验

- Hysing 工况二每直径 8 格时，把局部曲率评价点移到本格 PLIC 线段中点，三组参考平均速度的 RMS 误差从 17.0193 增至 17.0695 mm/s，裙部面积差从 171.114 增至 171.590 cm²。保留拟合原点默认值，继续复算每直径 16 格。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/ec40df6105ddbdf5711b0f43219eabc59f4c4e73/docs/GAP-FVM-TWOPHASE/HYSING-FACET-MIDPOINT-8.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/b3e5b779005814237c3eed887878b5cda9e4a420/docs/HYSING-FACET-MIDPOINT-8.md)
- LVIRA 在 2–3 s 减半时间步后，y = 0.625–0.6875 m 条带的末态气相面积在每直径 24 格时为 16.08007 cm²，在 32 格时为零；三组独立参考为 4.48427–18.16348 cm²。32 格在 2.25–2.50 s 排空，时间步减半未恢复该条带气相。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/afcda4ab668476fa2ecafab85e3ea19c4a888ead/docs/GAP-FVM-TWOPHASE/HYSING-LVIRA-LATE-STEP-BAND-TRANSFER.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/f15f3ba69140845e11aadec2f6c7e1bba30a5272/docs/HYSING-LVIRA-LATE-STEP-BAND-TRANSFER.md)
- TensorDEM 的 47³ 晶格包含 1,290,898 条永久黏结，解析计数误差为零。两步后未黏结重叠数为零，旧实现与批量初始化的有序黏结、位置和速度哈希一致。历史 CPU 耗时 3.9736 s/步。GPU 两秒门槛和断键后活动接触的吞吐量仍待测量。[TensorDEM](https://github.com/cxs503/TensorDEM/blob/3a8a785fd2166831c61df08ac5283b9eb9d4129c/docs/benchmarks/bonded-100k/README.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/1c694671dc8d4ed586c4701fd266e8dacff6bb54/docs/DEM-BONDED-WORKLOAD.md)

### 同 Eo 数的速度参考与 DH36 均布载荷下界

IN99-N01 的 Eo=10 档黏度比为 55，槽宽四个直径；Hysing 工况一对应 10 和两个直径。在同一无量纲时窗 [1.875, 2.5] 中，三组 Hysing 气相均速为 0.215651–0.216269 m/s。旧算例 CPU 两次重放得到 0.432976 个重力速度单位，三维无界关联式下仍低 48.94%。复现应同时核对末态相分数。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/e0897f365ae3db96510de4156e163d480b626b63/docs/in99-n01-two-phase-campaign/REFERENCE-BASIS.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/4099cab3f40da33b3c3bf33ed5469b25072ffc80/docs/FVM-BUBBLE-VELOCITY-WINDOW.md)

对 2 × 1 m DH36 板全板均布加载，交叉配对再分配矩形的宽高后，认证下界由 0.524118 提高至 0.524683 MPa，对运动学上界 0.529146 MPa 的剩余区间为 0.8435%。中央 0.5 × 0.5 m 斑载的区间仍为 4.3586%，后续应针对该载荷检查静力场的空间分辨率。[TensorFEM](https://github.com/cxs503/TensorFEM/blob/66b71c2a72d3b18cf91bbb9ecdc702be3193578e/docs/DH36-CROSSED-PATCH-EXTENTS.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/b616612284f68d72ce5047a956ec775c0f23241b/docs/DH36-CROSSED-PATCH-EXTENTS.md)

### Hysing 实测速率的相似数与近峰值持续时间

工况一和二在三套基准单位下，从静止推进至 0.15 s。逐个测量值按 SI 核对 Re、We、Ca、Fr，最大相对换算差为 4.44×10⁻¹⁶。每直径 8 格的工况二 We 为 2.04920，三组独立参考为 1.92516–1.98462。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/6157bf656e2d192080a2ad0410799dd310273d41/docs/GAP-FVM-TWOPHASE/HYSING-RISE-SPEED-GROUPS.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/8311c9ce8fc126c7fa8496743627ac06dbe87b51/docs/HYSING-RISE-SPEED-GROUPS.md)

完整三秒中，工况二每直径 32、48 格的 We>15 累计时长分别为 0.34431、0.33341 s，独立参考为 0.34201–0.50002 s。两档网格最后一次离开阈值均在 0.92 s 前，TP2D 和 FreeLIFE 最后离开阈值晚于 2.04 s，MooNMD 则为 0.92983 s。第二速度峰需逐组评价。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/a70cb10be4c08d757f73fa7615678815e6295ff0/docs/GAP-FVM-TWOPHASE/HYSING-WEBER-HISTORY.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/8d3d83d34e02e070bdf42f8be9094eccc02743c1/docs/HYSING-WEBER-HISTORY.md)

### Hysing 曲率评价点及时间步长与 DH36 固定平衡场的可达载荷

每直径 16 格时，在 PLIC 接收线段中点评价曲率，速度 RMS 从 3.92136 降至 3.89871 mm/s，裙部面积差从 62.9154 降至 59.3058 cm²，跨单位最大去均值压差从 4.5574×10⁻⁵ 降至 3.5329×10⁻⁵ Pa。该趋势与 8 格不同，24 格正在独立复算。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/01c448846d78f4173d5302c4d7a9c56bebfed816/docs/GAP-FVM-TWOPHASE/HYSING-FACET-MIDPOINT-16.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/dfa3d1fe30c830f899fce1f257f9fa6b15c490c6/docs/HYSING-FACET-MIDPOINT-16.md)

在每直径 24 格的拟合原点基线上，时间步减半使跨单位最大压差从 0.128401 降至 0.036025 Pa，而物理裙部面积差从 44.8875 增至 54.9997 cm²。分别判读物理误差与跨单位误差。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/84f364658343cbc305fea46a480c354c6e311bdf/docs/GAP-FVM-TWOPHASE/HYSING-WEIGHTED-FRAME-HALF-STEP-24.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/d1b90c41a8fa9d2a58b9da1b589478660514b37a/docs/HYSING-WEIGHTED-FRAME-HALF-STEP-24.md)

对同一 DH36 平衡场自适应细分 Bernstein 控制块。2 × 1 m 板全板受压的下界增至 0.524836 MPa，距运动学上界 0.8145%。中央方斑工况的固定场在双精度下到达其幅值上限，剩余 4.3586% 的区间需改变弯矩场或改进运动学界。[TensorFEM](https://github.com/cxs503/TensorFEM/blob/9c5a90796a2521ba1c350822f79ce9985b54b256/docs/DH36-FIXED-FIELD-CERTIFICATE.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/bc4d6b82135aa25716aca8c4f12c209ed2ba980f/docs/DH36-FIXED-FIELD-CERTIFICATE.md)

### 界面线段积分与十万颗粒加载接触

Hysing 工况二每直径 8 格时，整段曲率拟合将跨单位去均值最大压差从 6.7093×10⁻⁶ 降至 1.0731×10⁻⁷ Pa，但速度 RMS 从 17.0695 增至 17.1589 mm/s，裙部面积差从 171.59 增至 171.96 cm²。下一项复算每直径 16 格。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/c3b825f208077208f2f01253af28eda8dbf0e7e8/docs/GAP-FVM-TWOPHASE/HYSING-INTEGRATED-SEGMENT-8.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/6c97a271814677f4a6fa7d2ac43f266afb8021c1/docs/HYSING-INTEGRATED-SEGMENT-8.md)

47³ 离散元预裂晶格含 2,209 个同时受力的颗粒接触。0.002 m 压入时右半试样受力 22,090 N，接触势能 22.09 J，第一步冲量 0.744824 N·s；逐节点最大力误差 5.07×10⁻¹⁴ N。[TensorDEM](https://github.com/cxs503/TensorDEM/blob/7ac501dc814f6b7e7ef45c80d43048c23844eca5/docs/benchmarks/bonded-100k/LOADED-PLANE.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/cd3a5a2da4eac0f00f2e72d2d13c31c5ce008823/docs/DEM-PRECRACKED-LOADED-PLANE.md)

按分桶坐标复用候选对，在四轮交错 CPU 比较中得到相同力学结果。完整工况进程 CPU 时间中位数从 10.382 变为 4.836 s；单步墙钟中位数从 4.821 变为 2.221 s。CUDA 两秒门槛仍待实机验收。[TensorDEM](https://github.com/cxs503/TensorDEM/blob/6d88926a478fd12d598ef0fc9cad60f37201d1ec/docs/benchmarks/bonded-100k/CELL-CACHE.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/f947a16ec5d14c8b1f2cabcdf8afd8545e3181e9/docs/DEM-CONTACT-CELL-CACHE.md)

### Hysing 工况二晚段上升速度

在 1.5–3 s 内，把每一步的计算速度与 TP2D、FreeLIFE 和 MooNMD 三条分段线性曲线逐时对齐，并在交点处分段积分。Youngs 从每直径 32 格加密到 48 格后，低于全部三条参考曲线的时间从 0.31536 增至 0.62089 s，超界速度的均方根误差从 0.91221 增至 1.18522 mm/s。32 格 LVIRA 把末秒步长减半后，该误差仅从 0.87116 降至 0.87001 mm/s。晚段速度仍是开放缺口。两次后处理逐字节一致。[求解器工况、参考与复算](https://github.com/cxs503/TensorFVM/blob/35f4ae0cd818f2c1b490ba9dc1eab736dedc8b7a/docs/GAP-FVM-TWOPHASE/HYSING-SPEED-ENVELOPE.md) · [中文案例与手算练习](https://github.com/cxs503/TensorAcademy/blob/ba96f1e6efa6a5f5d30f071804baa6a527b4d9a7/docs/HYSING-SPEED-ENVELOPE.md)

### Hysing 单位换算对气泡平均速度的影响

每直径 8 格的工况二在 3 s 时，SI 与第二套单位各接受 768 步。换算值减 SI 值的气泡平均速度差为 +3.204×10⁻¹¹ m/s，其中速度场项为 +1.559×10⁻¹¹ m/s、气相权重项为 +1.645×10⁻¹¹ m/s。SI 气泡速度为 0.198846534 m/s。三组公开解的速度误差和两次复算已归档。这个工况的绝对速度误差远大于单位换算差。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/df39e9f157495fa1ee644b3096881a90f079d7c8/docs/GAP-FVM-TWOPHASE/HYSING-UNIT-RISE-BUDGET-8.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/dde3096d4f80a64bafc2d73594945418e2b552c3/docs/HYSING-UNIT-RISE-BUDGET-8.md)

### Hysing 工况二的整段拟合与曲率取值位置

每直径 16 格，对界面整段积分来拟合抛物线，再取接收界面中点曲率。速度对三组参考均值的 RMS 为 3.96880 mm/s，裙部平均对称差为 61.63799 cm²。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/08254b93b3432bf232a6686beebc6235e6cb45f5/docs/GAP-FVM-TWOPHASE/HYSING-INTEGRATED-SEGMENT-16.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/40bbc0056071c6cb67c1697750c3d0619d856f26/docs/HYSING-INTEGRATED-SEGMENT-16.md)

每直径 8 格，保持拟合方式不变，沿接收线段的切向投影平均曲率。速度对三组参考均值的 RMS 为 17.07823 mm/s，裙部平均对称差为 171.06433 cm²。三种静态网格的解析椭圆检验显示，取平均对于不同分辨率及旋转角的影响不同。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/9c6b9b30ad4403545eb8f7e6ea9b15f938139bfd/docs/GAP-FVM-TWOPHASE/HYSING-PROJECTED-CURVATURE-8.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/d9e64ae0d6f9422616fab4d42963079a03a8fc32/docs/HYSING-PROJECTED-CURVATURE-8.md)

### Hysing 晚段速度偏差的变号与单位误差分解

Youngs 每直径 32 格加密到 48 格，1.5–2.25 s 的平均速度相对三组参考均值从 −2.5213 变为 −3.6251 mm/s，2.25–3 s 从 +2.5082 变为 +1.7005 mm/s。后续对速度源项的比较须分别保留这两个时间窗。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/82b19124dd8cfd9a0a0960c4e0b04948052b5e0d/docs/GAP-FVM-TWOPHASE/HYSING-VELOCITY-ERROR-COMPONENTS.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/1230b22e694fc3c542bf24fe8c8a25db07e5ca46/docs/HYSING-VELOCITY-ERROR-COMPONENTS.md)

每直径 16 格，3 s 两套单位的整泡平均速度差为 −8.6265×10⁻¹⁰ m/s，场变化与气相权重变化部分抵消。SI 速度为 0.215627471 m/s，对三组终速的有符号误差依次为 −1.188、+10.272、+2.455 mm/s。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/a2fdf4697b4ee5da8520e773f7a3a2492c3e8a8d/docs/GAP-FVM-TWOPHASE/HYSING-UNIT-RISE-BUDGET-16.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/4947dbf9139a97d65fd68f54471f7b7591f00954/docs/HYSING-UNIT-RISE-BUDGET-16.md)

### Hysing 每个接受步的速度变化与时间窗入口偏差

每直径 8 格的工况二，在 1.75–2 s 时间窗入口相对三组均值快 14.142 mm/s，窗内平均偏差却为 −3.969 mm/s。速度场变化对窗内时间平均贡献 +24.439 mm/s，气相权重变化贡献 −36.911 mm/s，参考平均增量为 +5.640 mm/s。六个等长窗口中，这一段相对入口的误差向负方向变化最多。从静止重放两次，每步通过独立归档的时刻与上升速度核对。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/ca2e6cf1926c2043175f7de05100f4f2a220a9ae/docs/GAP-FVM-TWOPHASE/HYSING-WINDOW-RISE-INCREMENTS-8.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/d64c64444bb535b1d80fb76dc84658e8960704d8/docs/HYSING-WINDOW-RISE-INCREMENTS-8.md)

### Hysing 局部界面重构与 JBC 龙骨截面约束

每直径 8 格的 Hysing 工况二，在 1.75–2 s 的步起点切换为 ELVIRA，恢复 Youngs 后 2.25–3 s 的速度均值偏差从 −18.6339 降至绝对值为 9.8926 mm/s 的负偏差。但 3 s 裙部平均对称差从 176.9326 增至 215.8242 cm²。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/44d0030ed66aad7475a12a8d23a518f15ba42c08/docs/GAP-FVM-TWOPHASE/HYSING-LOCAL-TRANSPORT-WINDOW-8.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/4a90dd8b2a9237823360bd45c44b787bdd311f61/docs/HYSING-LOCAL-TRANSPORT-WINDOW-8.md)

JBC 的公开剖面在 41 个站位中有 38 个含 z=0 的采样点。以各站观测到的最大半宽作该站龙骨外半宽的下界，双线性积分的排水区间收紧至 181,355.86–185,054.61 m³。下界高于全船独立参考 1.674%。在这些点属于有效船壳的前提下，补齐剩余空白不能达到 1% 目标。下一项须检查截面裁剪及站间插值。[TensorCAD](https://github.com/cxs503/TensorCAD/blob/cc046318ec2f7e708c1530e450e468740bcb428b/docs/benchmarks/jbc-design-scale/KEEL-SECTION-SUPPORT.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/7a924ddc8e333659eee1ca2e89ce6e5bf7ad52d9/docs/JBC-KEEL-SECTION-SUPPORT.md)

### 加权曲率在 32 格的单位敏感性及 JBC 站距检验

Hysing 工况二采用加权曲率拟合坐标系。每直径 24 格加密至 32 格时，裙部对称差从 44.8875 降至 35.7954 cm²，速度 RMS 从 2.20037 升至 2.40377 mm/s。两套单位独立推进至 3 s 的最大压差从 0.1284 升至 1.6981 Pa。32 格的混合或相归属不同单元占去均值压力平方误差的 68.216%。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/0b94c489e670f252406e3a22092d56bd1271364d/docs/GAP-FVM-TWOPHASE/HYSING-WEIGHTED-FRAME-GRID-32.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/53b6ca170c58b91df4592cffb83cfdb0290b4907/docs/HYSING-WEIGHTED-FRAME-GRID-32.md)

JBC 保持龙骨约束与垂向型值，从 7 m 站距抽稀至 28 m，不同起点使体积下界降低 2,075.99–2,537.33 m³。四种粗网格下界均落入全船参考的 1% 范围，而保留全部站位时下界仍高 1.674%。优先复查船首 252–280 m 区段的几何与裁剪。[TensorCAD](https://github.com/cxs503/TensorCAD/blob/d5c9cd9dd40467526540d3bc5257c835c1eacbd1/docs/benchmarks/jbc-design-scale/STATION-SPACING.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/5e7a04709c244fa9b933c7bc0a062882f65e4e98/docs/JBC-STATION-SPACING.md)

### 用 JBC 的密集水线检查船首型值

取 x=252–279 m、z=0.825–16.5 m 的共同覆盖条带，20 层水线给出局部体积 11,545.05 m³。7 m 站距型值高出 1,289.04 m³；其节点间连直线项为 −79.24 m³，节点半宽差项为 +1,368.28 m³。28 m 站距的两个分量分别约为 −1,305 和 +1,301 m³，抵消后仅差 −4.27 m³。三种路线来自同一公开几何，仍需原始裁剪面检验艏球。[TensorCAD](https://github.com/cxs503/TensorCAD/blob/832f49af76684de51cf370b43c3eccdde5c1f220/docs/benchmarks/jbc-design-scale/BOW-WATERLINES.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/b65202bfe91dbe47f4ca8c54534be7fabc878f39/docs/JBC-BOW-WATERLINES.md)

### Hysing 每直径 16 格的第二速度峰与局部界面重构

从静止两次重放全部 3005 个接受步。相对窗口入口，速度均值偏差向负方向变化最多的时窗仍为 1.75–2 s，变化量为 −7.4925 mm/s。该窗入口高估 2.2145 mm/s，窗口平均低估 5.2780 mm/s。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/801de5bebde5a6b64539a53a0e158b95d5e8f8d6/docs/GAP-FVM-TWOPHASE/HYSING-WINDOW-RISE-INCREMENTS-16.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/e40d243980962683a62c1dfa12baec944755bd7f/docs/HYSING-WINDOW-RISE-INCREMENTS-16.md)

仅在 [1.75,2) s 的接受步起点将 Youngs 改为 ELVIRA，切换窗的平均偏差由 -5.2780 变为 -5.1441 mm/s，恢复后的 2.25–3 s 从 +2.0941 变为 +2.3242 mm/s。逐步前缀与参考裙部面积均已核对。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/8c71b8e5a20e146c22668cd4f8cb163c6a354956/docs/GAP-FVM-TWOPHASE/HYSING-LOCAL-TRANSPORT-WINDOW-16.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/23839c53bb752f9085f1721ad4fb350a7ae9a3c1/docs/HYSING-LOCAL-TRANSPORT-WINDOW-16.md)

### 16 格 Hysing 接收界面投影区间的曲率平均

固定同一整段最小二乘拟合，把接收界面的中点曲率改为投影区间均值。每直径 16 格，速度 RMS 从 3.968803 变为 3.968105 mm/s，3 s 裙部平均对称差从 61.6380 降至 60.3573 cm²。独立换算单位的最大去均值压差从 8.7661×10⁻⁵ 降至 1.9681×10⁻⁶ Pa，变化方向与之前的 8 格单位试验相反。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/e1207af7dc21124e183033191c525cc8a2b11837/docs/GAP-FVM-TWOPHASE/HYSING-PROJECTED-CURVATURE-16.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/00fa2830f2705f70416343b5863ff1b4f7a4a397/docs/HYSING-PROJECTED-CURVATURE-16.md)

### JBC 型值表与水线站位读数

20 条浸水水线给出 765 个有完整 7 m 窗口的站位记录。中心插值与表值的 RMS 差为 0.7541 m，窗口最大半宽的 RMS 差为 0.1247 m。船艏 80 个记录分别为 1.5258 m 和 0.3170 m。公开水线和型值表来自同一几何，局部 RMS 差仅检验取样口径，仍需独立船体曲面核对。[TensorCAD](https://github.com/cxs503/TensorCAD/blob/f5ce01c8a7aa391d2d74e401c625d1f4e7c7ad47/docs/benchmarks/jbc-design-scale/STATION-ORDINATES.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/4e33ba930b1a59965e0acaccfa8df303b01d3825/docs/JBC-STATION-ORDINATES.md)

### Hysing 两个速度峰的物理时钟

工况二在每直径 16、24、32、48 格分别对照三组独立速度参考。按第一峰对齐后，第一窗口 12 对中有 11 对速度 RMS 上升。把同一时间差沿用到第二窗口，只有 5 对改善。继续以原物理时钟同时检验速度与轮廓。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/a49d5144cde1109c9ad63a2b8c2cb3ae278b415e/docs/GAP-FVM-TWOPHASE/HYSING-PEAK-CLOCK-TRANSFER.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/965df463bef1997092fdad0791db217147a426f1/docs/HYSING-PEAK-CLOCK-TRANSFER.md)

### Hysing 工况二的密度单位不变性

- 每直径 16 格，密度单位改为 999 kg/m³ 时，以换算后的材料重新计算比值会改变独立时钟下的三秒末态。原算法的体积分数最大末态差为 5.8741e-05，速度最大末态差为 0.00024701 m/s。[求解器归档](https://github.com/cxs503/TensorFVM/blob/5c89e9c9771011d55c1db1bef190b2add0df6c8b/docs/GAP-FVM-TWOPHASE/HYSING-RT0-DENSITY-UNIT-CLOCKS-16.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/bba16c6f632c757cbc482d39f4be5e2c70331a3a/docs/HYSING-RT0-DENSITY-UNIT-CLOCKS-16.md)
- 使用已发表 SI 材料先计算密度比、单位液相密度的黏性系数和毛细系数后，基准应力和平面应力重建分别走完 2996 和 2997 个独立步；两种密度单位的每步时间、速度和界面场均一致，恢复为 Pa 的压力峰值差为 2.274e-13 Pa。原有 SI 轨迹和三组参考的物理误差均保留，下一项验收继续考核三秒裙部的实际交集。[求解器归档](https://github.com/cxs503/TensorFVM/blob/ae5c6d4753dc347a25ec0c4f319ea3fc59e2eec6/docs/GAP-FVM-TWOPHASE/HYSING-CANONICAL-MATERIAL-UNITS.md) · [中文教程](https://github.com/cxs503/TensorAcademy/blob/2b4d702c1ab9462448483e01deacc41126dbfb07/docs/HYSING-CANONICAL-MATERIAL-UNITS.md)

### 用同一外部求解器的逐级结果衡量 Hysing 对标差异

两工况共 22 份公开时间序列。在工况二的 1.5–3 s，FreeLIFE 和 MooNMD 最后两级的速度 RMS 差分别为 6.081 和 0.118 mm/s，每直径 48 格的 TensorFVM 对两组最细解分别为 6.022 和 1.422 mm/s。三个组的圆度误差均超过相应参考最后一次细化的变化。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/a9206ae7adbd693b00f23d66f7d767f403d44545/docs/GAP-FVM-TWOPHASE/HYSING-PUBLISHED-REFINEMENT.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/8362871de0b7fb204a7bc101f046a5e0a912c4ad/docs/HYSING-PUBLISHED-REFINEMENT.md)

工况二的九份公开轮廓显示，TP2D、FreeLIFE 最后两级的裙部面积差分别为 24.905、70.787 cm²，同一 TensorFVM 48 格轨迹对其最细轮廓分别为 23.395、53.026 cm²。MooNMD 只发布了一级末态轮廓。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/29c5eeb1ea004164c95bc278a9cd0c437151d1c2/docs/GAP-FVM-TWOPHASE/HYSING-PUBLISHED-SHAPE-LEVELS.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/b672c7280ae992863341d3af83d4ec240a923eb5/docs/HYSING-PUBLISHED-SHAPE-LEVELS.md)

按抛物线弧长平均拟合曲率后，8 格的速度 RMS 从 17.0782 降至 17.0709 mm/s，裙部差从 171.0643 增至 171.0773 cm²，跨单位最大去均值压差从 9.25×10⁻⁶ 降至 1.13×10⁻⁷ Pa。继续在 16 格上分别检验几何和物理误差。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/7d7adf44881624221b6c680366de3f61b49cab34/docs/GAP-FVM-TWOPHASE/HYSING-ARC-MEAN-CURVATURE-8.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/6cb896e4df26153d3f378ff668ce0ec6411f3456/docs/HYSING-ARC-MEAN-CURVATURE-8.md)

### Hysing 总面积与 DH36 钢板的局部铰线虚功

每直径 48 格的 Hysing 两工况，0–3 s 总气体面积相对首样本的峰值漂移分别为 7.36×10⁻¹¹ 和 2.27×10⁻¹⁰ cm²。面积通过本次守恒检查，裙部位置误差需继续按独立轮廓验收。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/f52045f5d3ef4ba635ee6bc0d7783caebff0eefd/docs/GAP-FVM-TWOPHASE/HYSING-AREA-CONSERVATION.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/746d355ba8b81519a4530409415eb236f616eef7/docs/HYSING-AREA-CONSERVATION.md)

2 × 1 m 板中央方斑的静力场与屋脊机制仍相差 89.306 kPa。斑外对角线贡献 83.927 kPa，占 93.98%，中央屋脊仅占 0.192 kPa。下一步优先在斑外未加载区检查对角线的法向弯矩。[TensorFEM](https://github.com/cxs503/TensorFEM/blob/e27dd6171c9c5e8911a9db4574e24dd623641a94/docs/DH36-HINGE-WORK-GAP.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/2d05937f9d695902c1bdc7dcbf3220ea4235a82f/docs/DH36-HINGE-WORK-GAP.md)

### DH36 钢板铰线法向与最小主弯矩

中央方斑载荷下，斑外对角线的 83.927 kPa 虚功差中，56.733 kPa 来自铰线法向与最小主弯矩方向不一致，27.194 kPa 来自最小主弯矩距负塑限的余量。长条斑的方向项占该区域差距的 72.08%。下一次拟合将同时调整平衡弯矩分量，并用全板屈服条件重新认证。现有上下界保持为 1.959638–2.048945 MPa（中央方斑）。[TensorFEM](https://github.com/cxs503/TensorFEM/blob/96d3932ddba2f572e86317367bed483cc47287e2/docs/DH36-PRINCIPAL-HINGE-GAP.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/17e817805cae918c791850646cda8d0cd3098612/docs/DH36-PRINCIPAL-HINGE-GAP.md)

### 用沿对角线布置的平衡场收紧 DH36 静力下界

对 2 × 1 m 板中央 0.5 × 0.5 m 方斑，重新拟合条带分量和五组位势核心，经全板主弯矩认证，静力下界由 1.959638 提高至 1.961223 MPa。独立运动学上界为 2.048945 MPa，剩余区间占上界的 4.2813%。全板均布矩形的区间缩至 0.7680%，均布正方板与精确解一致。下一项联合调整全部平衡分量并重新认证。[TensorFEM](https://github.com/cxs503/TensorFEM/blob/8f9c82aa7ac0bca85b728cd1ff19b6b2710ca276/docs/DH36-RIDGE-MOMENT-REFIT.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/d8c3beb36f580a3de19ec7d6d9d19bc32d35f499/docs/DH36-RIDGE-MOMENT-REFIT.md)

### Hysing 留出网格检验与 DH36 塑限区间

- Hysing 工况二用每直径 16、24、32 格预测 48 格，九组时间窗与观测量中三组有正阶解。前半程圆度的预测误差为 0.0000445，直接沿用 32 格为 0.000755。后半程 48 格平均圆度仍比最近的独立参考高 0.1095，三个速度窗口均无正阶解。后续细化以实测速度和裙部几何为验收依据。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/df255b6184865ceea5e93e45f5592afe4c1ed67b/docs/GAP-FVM-TWOPHASE/HYSING-HELDOUT-REFINEMENT.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/7d46383ae855364014420be76677df3d52a16d61/docs/HYSING-HELDOUT-REFINEMENT.md)
- DH36 的 2 × 1 m 板在中央 0.5 × 0.5 m 受压时，联合调整平衡场系数使静力下界由 1.961223 升至 1.962708 MPa，运动学上界 2.048945 MPa，剩余区间占上界的 4.2088%。全板均布矩形剩余 0.6588%。下一组对照用相同初值与步幅检验交叉布置的位势函数。[TensorFEM](https://github.com/cxs503/TensorFEM/blob/a91aa047febec95d542d162de2b657ef042af438/docs/DH36-JOINT-COEFFICIENT-REFIT.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/4b5c3ed096781f6c75554590ada8394226c4f2d1/docs/DH36-JOINT-COEFFICIENT-REFIT.md)

### 从独立力参考和等预算对照定位两类误差

- 对半轴比 4:1 的水平椭圆，以每条弧的端点切线差计算解析毛细力。四个亚格偏移上，单方向 32 格时投影平均曲率的逐格向量相对误差平均为 60.971%，弧长平均为 61.059%；128 格二者均为 5.215%。下一项将法向与曲率大小对误差的贡献分别量化。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/90c764736e5b1afe74dda1229d6ba00604c9e960/docs/GAP-FVM-TWOPHASE/ELLIPSE-CAPILLARY-RESULTANTS.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/f4303e526bd13ac711980ca8f2e9c8e77c30d67c/docs/ELLIPSE-CAPILLARY-RESULTANTS.md)
- 对 2 × 1 m DH36 简支板的中央 0.5 × 0.5 m 压力斑，相同起点、步幅和切平面预算下，原位势组认证下界 1.963232 MPa，交叉位势组 1.964571 MPa，运动学上界 2.048945 MPa，剩余区间占上界 4.1179%。保留四个工况的两组完整场和虚功误差。[TensorFEM](https://github.com/cxs503/TensorFEM/blob/77ff03eea8314e6be5629c7fbcab7cf84859b290/docs/DH36-CROSSED-RIDGE-CONTROLS.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/25b34fb80bcfbca563ad96439fe0594c117effcf/docs/DH36-CROSSED-RIDGE-CONTROLS.md)

### Hysing 曲率、跨单位压力和解析力误差

- 工况二每直径 16 格，弧长平均曲率从静止推进到 3 s，相比三组独立速度均值的 RMS 误差为 3.9684 mm/s，末态裙部面积平均对称差为 60.4148 cm²。不同长度、速度与密度单位下独立计算的最大去均值压差为 2.91 × 10⁻⁶ Pa。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/03548d97cd0269c646497352678d6a12584b5efe/docs/GAP-FVM-TWOPHASE/HYSING-ARC-MEAN-CURVATURE-16.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/31af159b1c85b9e9cb595f35a752864096c6414c/docs/HYSING-ARC-MEAN-CURVATURE-16.md)
- 水平 4:1 椭圆在 32 格、四个偏移上，弧长平均的逐格相对 L2 力误差平均为 82.890%，单元内最优常数曲率可达到的下限为 10.572%。各工况曲率取值造成的平方误差占比平均 93.584%。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/1705883fbe5363ef958c3182c67170a3c09f278e/docs/GAP-FVM-TWOPHASE/ELLIPSE-CURVATURE-FORCE-FLOOR.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/0112920c5503cefe0094f85c198054d8fb902a47/docs/ELLIPSE-CURVATURE-FORCE-FLOOR.md)
- 在抛物线拟合回退单元改用切线力投影，在 24 组椭圆中有 9 组的相对 L2 误差低于弧长平均。独立最小二乘与端点切向测试核验了该公式，后续用完整 Hysing 动态轨迹判断实际收益。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/a6b8156680604690407a31c0664b449357e48c32/docs/GAP-FVM-TWOPHASE/ELLIPSE-TANGENT-FORCE-CURVATURE.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/9cc974bc99c20d6cf15b5c4049e6a7fe949b61b3/docs/ELLIPSE-TANGENT-FORCE-CURVATURE.md)

### Hysing 工况二的细网格单位敏感性与局部受力

- 每直径 32 格，互补通量使末态微量相单元由 7597 减至 401，裙部面积平均对称差由 38.165 减至 37.989 cm²。速度 RMS 由 2.306811 变为 2.307702 mm/s；3 s 时两套单位的最大压差由 257.887 升至 276.325 Pa。互补通量的去均值压力 RMS 为 4.330 Pa，空间常数偏移约为 10⁻¹³ Pa。下一项在同一物理终点按两轨迹的相态划分压力误差，并独立分解上升速度差。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/bfda2dff2d64e671eada29e0dc5bae062d4f709a/docs/GAP-FVM-TWOPHASE/HYSING-COMPLEMENTARY-SPLIT-32.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/fb41bcd3e24141a95a294b1fa28f8a1c7ae9fb4c/docs/HYSING-COMPLEMENTARY-SPLIT-32.md)
- 解析椭圆按实际曲率模板划分逐格合力平方误差。单方向 64 格下，水平与旋转 31° 椭圆的邻格外推分别贡献 86.538% 和 96.757%；下一项用法向一致、同侧直接解析的供体检验限制斜率外推。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/73b27390bfbcb9b53e12a2ee47a3f90430915d43/docs/GAP-FVM-TWOPHASE/ELLIPSE-CURVATURE-ROUTE-ERROR.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/ec188e76aefd8b0968864f39003bc9c15382c7df/docs/ELLIPSE-CURVATURE-ROUTE-ERROR.md)

### Hysing 自适应时钟与壁面载荷，椭圆曲率外推

- 工况二每直径 8、16、32 格，在 0.025 s 终点核对两套单位的压力和中心力矩。32 格的最大去均值压差为 3.18 × 10⁻¹⁰ Pa，竖向壁面压力合力差为 5.15 × 10⁻¹¹ N/m。双线性解析压力与静水验证壁面积分。在四个物理时刻插值观测后，三张网格上的终点压力、载荷差和步数均逐项复现。这些短时结果与 3 s 的 276.325 Pa 长窗差异须分别检验。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/c381e3319e4104460f32a2fa584199c0e13bed7a/docs/GAP-FVM-TWOPHASE/HYSING-TANK-WALL-PRESSURE.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/cd4f5facdda0efd1bfb3f2e34d3ac9af5bdc6f7e/docs/HYSING-TANK-WALL-PRESSURE.md) · [TensorFVM](https://github.com/cxs503/TensorFVM/blob/493f41b01b5f93619ac7405a6f8ec901aed58800/docs/GAP-FVM-TWOPHASE/HYSING-PRESSURE-SAMPLING.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/5a0f16438f485c182147125790eda11d27423c75/docs/HYSING-PRESSURE-SAMPLING.md)
- 单方向 64 格、旋转 31° 的 4:1 椭圆，限制同侧曲率外推将四个亚格偏移的平均合力相对 L2 误差由 37.4158% 降至 34.3619%。24 个工况中 17 组改善、5 组持平、2 组变差。带下载与对照曲线的课程已在两个浏览器宽度核验。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/64e7f13c1400bc85392c7ea423fb7f0513c6c7fa/docs/GAP-FVM-TWOPHASE/ELLIPSE-LIMITED-GRAPH-EXTENSION.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/3174abdc5b950d982ddc7ef80c3ed163545b4bb6/docs/ELLIPSE-LIMITED-GRAPH-EXTENSION.md) · [课程图表](https://github.com/cxs503/TensorAcademy/pull/621)
- 工况二每直径 8 格，从静止到 3 s 的切线力投影曲率对照中，速度 RMS 由 17.0709 增至 17.0803 mm/s，裙部面积误差由 171.077 增至 171.129 cm²。保持相同指标，在 16 格与限制斜率外推的完整动态计算中继续核验。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/245ab8d08b49267dd899b9c91b9853f2a714cc4b/docs/GAP-FVM-TWOPHASE/HYSING-TANGENT-FORCE-8.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/e5b9d88119f0a7c695da024778fc654d4aed61ef/docs/HYSING-TANGENT-FORCE-8.md)

### 跨单位压力的来源与钢板静力证书的几何适用范围

- Hysing 工况二，每直径 32 格，长度加权曲率。3 s 的去均值最大压差 126.181 Pa，RMS 4.5891 Pa。在同一接受步按起始场重放，相分数差对总压差的协方差份额为 96.832%，速度差为 3.167%。这些份额解释已有状态差如何影响该步，仍需溯源相场扰动。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/192008436671b5ae6e81039795da03a9ebb1d276/docs/GAP-FVM-TWOPHASE/HYSING-LENGTH-ACCEPTED-PRESSURE-SOURCES-32.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/ab6cc7439ceb023c4e3296093d9758d8c4229374/docs/HYSING-LENGTH-ACCEPTED-PRESSURE-SOURCES-32.md)
- 每直径 8 格，限制同侧供体斜率使 3 s 最大去均值压差从 8.72×10⁻⁶ 降至 4.28×10⁻⁷ Pa；速度 RMS 从 17.0803 增至 17.0903 mm/s，裙部平均对称差从 171.129 增至 171.172 cm²。在另一组互补通量、已解析供体的独立轨迹中，13 个观测显示末态 0.0487 Pa 低于 2.75 s 的 0.0766 Pa；继续加密同一轨迹上的观测。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/7e8ed3632448571656e2fac2beed4fa1415bfeab/docs/GAP-FVM-TWOPHASE/HYSING-LIMITED-EXTENSION-8.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/0cc3f3f18516a68bb12db3f6a0897dc0d63ed467/docs/HYSING-LIMITED-EXTENSION-8.md) · [TensorFVM](https://github.com/cxs503/TensorFVM/blob/09fc5cacbc7f48077bd2e27779156297ace5b555/docs/GAP-FVM-TWOPHASE/HYSING-PRESSURE-HISTORY-8.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/5901e9524755a3bff8aa30c27d86ec52ba7a43a6/docs/HYSING-PRESSURE-HISTORY-8.md)
- DH36 新增两轴屋脊最优上界与平衡场迁移。2 × 1 m 板和 0.5 × 0.5 m 中央斑同步旋转，静力下界 1.964571 MPa 与运动学上界 2.048945 MPa 保持一致。同时将两边减半，认证下界按 1/s² 提升至 7.858284 MPa。非等比缩放需重新检查全板主弯矩，例如 2.5 × 1 m 板的迁移下界只有 1.260626 MPa，上界 1.893796 MPa，下一项在新几何上拟合平衡系数。[TensorFEM](https://github.com/cxs503/TensorFEM/blob/c928a4f88212a6463528b3e4cc0f7002e4af64ef/docs/DH36-AXIS-AWARE-RIDGE.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/117c997d828168634d9b9e8f3f659d3360ee206b/docs/DH36-AXIS-AWARE-RIDGE.md) · [TensorFEM](https://github.com/cxs503/TensorFEM/blob/b74fc4d2bd9fef4c3fe946b5ab71ae0c66f3e204/docs/DH36-AFFINE-EQUILIBRIUM-TRANSFER.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/abb6a7a8db9e1e307a163e434e9f11e7d3cc444f/docs/DH36-AFFINE-EQUILIBRIUM-TRANSFER.md)

### 气泡压力观测分辨率与拉伸钢板承载区间

- Hysing 工况二，每直径 8 格的互补通量轨迹。按 0.0125 s 采样后，240 个观测中的去均值最大跨单位压差为 4.987615 Pa（2.35 s），此前 13 个观测的最大值为 0.076618 Pa。在 2.35 s 按协方差分解，两个时钟的端点场贡献 100.013%，时间权重贡献 −0.013%。到 2.325 s，权重贡献达 64.42%。下一项比较每直径 16 格的时序、端点相区和气相速度，检验细化后压差的分布。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/7453b712cefc35aade70efe248a72e2507f7e710/docs/GAP-FVM-TWOPHASE/HYSING-DENSE-PRESSURE-SAMPLING-8.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/7831f8e4fbf618eef547ff84b599a25a7fff9d38/docs/HYSING-DENSE-PRESSURE-SAMPLING-8.md) · [TensorFVM](https://github.com/cxs503/TensorFVM/blob/26ef15cf451917ee173334e235d40c8192662fa9/docs/GAP-FVM-TWOPHASE/HYSING-PRESSURE-INTERPOLATION-FRACTIONS-8.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/9ace74f6a5a2a4f90c16b999a8533ce897b0d50e/docs/HYSING-PRESSURE-INTERPOLATION-FRACTIONS-8.md)
- DH36 简支薄板，在三组拉伸几何上重新拟合平衡系数后，认证下界均有提高。2.5 × 1 m 板的区间为 1.333797–1.893796 MPa，仍占上界的 29.57%；0.75 × 2.4 m 板的剩余区间最大，占 53.44%。三个场在四个正弦试位移下的最大虚功残差为 9.31×10⁻¹⁰ N。后续优先收紧长窄板的全域下界。[TensorFEM](https://github.com/cxs503/TensorFEM/blob/d109dcb35973217514fa170a22f7e64b2b6da559/docs/DH36-STRETCHED-PLATE-REFIT.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/4dfcb7ded4dec33882278dba9ebc01e8c474c28a/docs/DH36-STRETCHED-PLATE-REFIT.md)

### 在拉伸后的目标几何上直接拟合静力场

- 同一组 DH36 简支板和中央载荷斑保持厚度 20 mm 与屈服应力 374.2 MPa；直接在三个目标几何上构造平衡基函数后，单独认证每个场的主弯矩。1.5 × 1、2.5 × 1、0.75 × 2.4 m 三组剩余区间依次降至独立运动学上界的 3.09%、11.94%、25.97%。最宽的长窄板下界由 1.475748 升至 2.346224 MPa，运动学上界为 3.169279 MPa。仍需检验新增应力重分布方式对长窄板的收益。[TensorFEM](https://github.com/cxs503/TensorFEM/blob/ff1595bf7f8db9cd26557624054c3fe5a9edd42d/docs/DH36-TARGET-GEOMETRY-FIELDS.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/6b03d815e5826e708ffd353d00389ab751bd3a3f/docs/DH36-TARGET-GEOMETRY-FIELDS.md)

### 从卫星窗口的守恒追踪到槽壁载荷与钢板虚功复核

- Hysing 工况二每直径 32 格，TP2D 左卫星窗口 3 s 的参考气相面积为 11.05083 cm²，LVIRA 模拟为 2.49717 cm²。末秒步长减半只改至 2.49722 cm²，逐步气相守恒残差小于 5×10⁻¹⁸ m²。对另一条 Youngs 轨迹重放全部 11895 个接受步，1.75–2 s 窗中入口速度偏差为 −1.2152 mm/s，窗平均为 −2.9488 mm/s。下一项按预测面速度与投影接受速度分解速度场增量。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/aee5a0791bae4967ddfb37bfba508a1401577113/docs/GAP-FVM-TWOPHASE/HYSING-LVIRA-SATELLITE-WINDOW-FLUXES.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/b2ad1abc343b244bd6c172ed0c3eaf8a54fe9b7e/docs/HYSING-LVIRA-SATELLITE-WINDOW-FLUXES.md) · [TensorFVM](https://github.com/cxs503/TensorFVM/blob/0bc5099f94a770b8be137155982631324029af9a/docs/GAP-FVM-TWOPHASE/HYSING-WINDOW-RISE-INCREMENTS-32.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/b71b2bc15ff4010cffbbdc18012637b68973f800/docs/HYSING-WINDOW-RISE-INCREMENTS-32.md)
- TensorFVM 的 RT0 轨迹入口可直接输出同一物理采样时刻的槽壁合力和中心力矩。每直径 8 格的 0.1 s 气泡，竖向合力为 −1652.860979 N/m，SI 与换算单位差 1.82×10⁻¹² N/m。下一项针对混合物竖向动量核对重力与压力冲量。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/063945f02f2d48579ad674021feb13f1b2db3dea/docs/GAP-FVM-TWOPHASE/HYSING-OBSERVED-WALL-LOADS.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/3cc8f9770460e2bea3be26893f20e19cf41cf47b/docs/HYSING-OBSERVED-WALL-LOADS.md)
- DH36 的长窄板（0.75 × 2.4 m）将重分布矩形从五个增至九个后，认证下界升至 2.358740 MPa。独立采用荷载边与脊线拟合网格并重建铰内功，三种几何的细化上界与各自的解析脊线机制在 MPa 的六位小数下一致。长窄板仍有约 25.57% 区间，其余两种分别为 3.09% 与 11.94%。[TensorFEM](https://github.com/cxs503/TensorFEM/blob/733d9c0c6ee66f4c66765af9f4f0f0f68a397942/docs/DH36-TARGET-REDISTRIBUTION.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/9f5ad7ffd1e721cd325d2af5d4bf8abaf8ac4b6a/docs/DH36-TARGET-REDISTRIBUTION.md) · [TensorFEM](https://github.com/cxs503/TensorFEM/blob/e011420da8022b72f68a2e295a5de5527fb93684/docs/DH36-TARGET-RIDGE-MESH.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/c5deb5024ddcab6c87ab320c70662c0466c496a8/docs/DH36-TARGET-RIDGE-MESH.md)

### 四网格互补通量、竖向冲量及 FSI2 观察器时钟

- Hysing 工况二，互补分裂通量四网格中，对三组参考平均速度的 RMS 依次为 16.415560、4.062000、2.168696、2.307702 mm/s。相应裙部误差为 176.994384、54.849061、56.981150、37.989144 cm²。每直径 16 格时的最大去均值跨单位压差为 1.358827 μPa；98 个混合或相区不一致单元贡献全域压差平方和的 22.87%，1794 个液相单元贡献 76.04%。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/2f6ff968f31048fc95889a3b859b734f33e21810/docs/GAP-FVM-TWOPHASE/HYSING-COMPLEMENTARY-SPLIT-16.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/d1e826f3fd449d18baaf90219ec501862e13daea/docs/HYSING-COMPLEMENTARY-SPLIT-16.md) · [TensorFVM](https://github.com/cxs503/TensorFVM/blob/d2409ab5bdc28cfcddff777883250274f6f6534f/docs/GAP-FVM-TWOPHASE/HYSING-COMPLEMENTARY-PHASE-PRESSURE-16.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/cc4379aa3cb137ef3b63615acd05552cc9729f8a/docs/HYSING-COMPLEMENTARY-PHASE-PRESSURE-16.md)
- 在另一个每直径 8 格的已解析曲率基线上重放所有 767 步。1.75–2 s 内，预测对速度场的窗口平均贡献为 −727.47 mm/s，投影到接受状态贡献 +751.91 mm/s。另行在三种网格和两套单位上核对槽壁压力、重力冲量和重构的混合物动量。到 0.1 s 时全槽剩余项依次为 −0.000247、−0.011489、−0.012949 N·s/m。后续用内面质量与单元中心压差定位边界外推的影响。[TensorFVM](https://github.com/cxs503/TensorFVM/blob/b1b19ba7542b51a138051f37265b0b88dd1a069d/docs/GAP-FVM-TWOPHASE/HYSING-RISE-PROJECTION-INCREMENTS-8.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/b441d3cedae929c5ec9ccfb5fc56a29395fc9e80/docs/HYSING-RISE-PROJECTION-INCREMENTS-8.md) · [TensorFVM](https://github.com/cxs503/TensorFVM/blob/5e4a8fdfbdec3933d5ad5801c49d45328a08e444/docs/GAP-FVM-TWOPHASE/HYSING-TANK-VERTICAL-IMPULSE.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/9b65d9c3e9a4f41c2e8ee5ea2c07805b3bb071e8/docs/HYSING-TANK-VERTICAL-IMPULSE.md)
- FSI2 在直径 0.1 m、平均流速 0.2 m/s 时，SPHinXsys 观察器的输出间隔对应 0.5 s。35–44.5 s 的相同窗口，0.01 m 半格夹持轨迹的均值上穿频率从 1.4725 降至 0.5316 Hz；0.02 m 轨迹从 0.3158 变为 0.3177 Hz。前一条原轨迹的 Hann 窗谱峰约为 0.5263 Hz。下一项用分频段的位移方差与重建后的上穿次数判断哪些频率影响这一差别。该测量尚未满足流固周期响应验收条件。[TensorSPH](https://github.com/cxs503/TensorSPH/blob/65880f79c0697c3547ab429eec8169936c8c0fdd/docs/xval_fsi2/FSI2-OBSERVER-CADENCE.md) · [TensorAcademy](https://github.com/cxs503/TensorAcademy/blob/58edf3490cd4d8360717d560d3441c1564e0207d/docs/FSI2-OBSERVER-CADENCE.md)

### Hysing 三项观测量和 FSI2 梁尖频带

- Hysing 工况二，按 TP2D、FreeLIFE、MooNMD 的逐时最小值和最大值建立三个参考区间。对已归档的互补通量轨迹积分，8、16、24、32 格在 0.01–3 s 内同时满足速度、形心和圆度三个区间的时长均为 0 s。到 32 格，单独看圆度仍有 2.91518 s 在范围外。下一次评估界面输运时，同报速度 RMS、终态裙部误差和三项各自的区间外时长，以检出改善一项却损失另一项的设置。[四网格实测](https://github.com/cxs503/TensorFVM/pull/1552) · [中文复算教程](https://github.com/cxs503/TensorAcademy/pull/655)
- FSI2 半格夹持算例，0.01 m 间距轨迹在 35–44.5 s 内，外部观测奈奎斯特频率 1 Hz 以上的位移方差占 5.00%，加 Hann 窗后为 6.92%。低通重建将均值上穿次数从 11 降到 4。评估延长时程的解时，应在相同窗口、相同输出间隔报告频率，并保留原生采样的频谱。周期响应仍待验收。[梁尖频带实测](https://github.com/cxs503/TensorSPH/pull/1230) · [中文复算教程](https://github.com/cxs503/TensorAcademy/pull/651)

### 从轮廓观测误差判断下一轮气泡曲率改进

在 3 s 对比形状时，MooNMD 的发表圆度为 0.514369907，需在 2.999439 s 与 3.004490 s 之间插值。取数表末行会用到 4.039896 s，把“模拟减发表值”放大 0.070691607。三组原始轮廓的五种网格及六个耦合末态场已经按正确时刻重算。[修正后的归档](https://github.com/cxs503/TensorFVM/pull/1556)

每直径 24 格的互补通量解在原始中心场上有 7 个气相闭合轮廓，总周长 2.083031 m；四邻平均后得到 1 个轮廓、1.733744 m，再将中心值转移到角点后为 1.723132 m。32 格时，TP2D、FreeLIFE、MooNMD 的原始轮廓经同样两步处理后分别缩短 12.92%、29.88%、13.06%。界面输运或曲率变更应同时比较原始终态、同网格参考的闭合圆度及气泡裙部重叠面积。[求解器实测](https://github.com/cxs503/TensorFVM/pull/1557) · [中文复算教程](https://github.com/cxs503/TensorAcademy/pull/662)

16 格同侧限制斜率曲率外推使三组参考均值的速度 RMS 从 3.969199 降到 3.959596 mm/s，末态裙部平均对称差从 60.390598 降到 60.329360 cm²，跨单位最大去均值压差从 3.172265 增到 18.67222 μPa。下一次用每直径 24 格的独立 SI 与换算单位轨迹检查三个量是否保持同方向；完成两次从静止起跑的复算后再更新结论。[16 格数值记录](https://github.com/cxs503/TensorFVM/pull/1553) · [练习](https://github.com/cxs503/TensorAcademy/pull/656)

### Hysing 壁面冲量与 FSI2 已发展流场的阻力

- Hysing 第二工况，每直径 8 格，0.025–3 s 的竖向壁面压力冲量差按 SI 减换算单位计。以每 0.0125 s 的固定采样积分为 +0.0094027474 N·s/m；合并两套接受时钟得到 1495 个节点，积分为 +0.0025233669 N·s/m。分别在两套原生节点积分再相减得到同值；全部 240 个物理时刻的力差与此前场积分的最大不一致为 5.44×10⁻¹³ N/m。解析二次压力核对了两套单位和非等距节点的二阶时间误差。下一项检查每直径 16 格时稀疏观测给出的符号变化。[求解器](https://github.com/cxs503/TensorFVM/pull/1559) · [中文案例](https://github.com/cxs503/TensorAcademy/pull/666) · [求解器](https://github.com/cxs503/TensorFVM/pull/1558) · [中文案例](https://github.com/cxs503/TensorAcademy/pull/663)
- FSI2 从共同 35 s 检查点推进至 45 s，梁侧变形面压力配置的 9615 个接受步及全部历史量独立重现。用文献给出的阻力均值与半幅形成区间，同相似力尺度换算为 [5.4032, 11.3032] N/m，记录区间长 9.99856 s。上越界 4.686250 s、下越界 4.653418 s、区间内 0.658893 s；阻力系数半幅 89.370087，对应参考 1.475。梁尖半窗振幅比 1.400，周期平稳性尚待验收。下一步从同一状态复算圆柱压力的核平均与线性拟合，隔离压力测量方法对整体系数的影响。[求解器](https://github.com/cxs503/TensorSPH/pull/1231) · [中文案例](https://github.com/cxs503/TensorAcademy/pull/665)

### 分相压力差、圆柱测点和壁面拟合秩

- Hysing 工况二每直径 24 格。互补通量的 SI 与换算单位轨迹各接受 6697 步，3 s 去均值压差最大 0.523064 Pa、全域 RMS 0.044975 Pa。4044 个纯液单元占压差平方和 84.273%，175 个混合或分类不一致单元占 11.328%。下一项保留相同压力基准，分四壁比较载荷和力矩并核对整体积分。[TensorFVM](https://github.com/cxs503/TensorFVM/pull/1560) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/670)
- FSI2 约 35–45 s 的 9615 步中，圆柱压力与总阻力的协方差占总阻力方差的 96.042%。在 35 s 冻结流场上将角向测点从 16 加密到 256，线性拟合水平力由 19.61249 变为 18.50203 N/m；同网格核平均为 33.40452 N/m。角向加密后，两种压力重构的差异仍然明显。短窗复算逐步保留两种面压力用于测量这项差异。[求解器](https://github.com/cxs503/TensorSPH/pull/1233) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/668) · [求解器](https://github.com/cxs503/TensorSPH/pull/1232) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/667)
- 二次壁面压力按局部设计矩阵的数值秩判定支撑。12 组解析压力、单位与精度组合中，满秩站修正后最大误差为双精度 2.27×10⁻¹³ Pa、单精度 1.22×10⁻⁴ Pa。势流圆柱 20 mm 粒距、3h 与 5h 流体层上的升力误差仍为 +27.39% 与 +24.23%，均超过 15% 门槛。后续曲面压力验证应分别记录邻域支撑、粒距和径向层厚。[求解器](https://github.com/cxs503/TensorSPH/pull/1234) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/671)

### 接受时间步上的冲量与圆柱载荷的空间灵敏度

- Hysing 工况二，每直径 16 格，SI 与换算单位各有 3005 个接受步。将两组壁面竖向合力的原生时间节点合并后，0.025 至 3 s 的冲量差为 +1.53045×10⁻⁸ N·s/m；每 0.0125 s 取样再积分为 +2.70047×10⁻⁸ N·s/m。该数值检验单位回归和输出频率，物理形状与上升速度的参考门槛仍独立评估。[求解器](https://github.com/cxs503/TensorFVM/pull/1562) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/674) · [累计冲量交互课程](https://github.com/cxs503/TensorAcademy/pull/675)
- FSI2 稀疏平壁二次场相对误差从 2.9821% 降到 0.09783%，但 20 mm 粒距的 240 步开发态窗口中，采用高阶圆柱压力时阻力系数半幅从 42.14 增至 82.84。一次拟合继续作为默认设置。[求解器](https://github.com/cxs503/TensorSPH/pull/1235) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/676)
- 在相同 35 s 检查点，每个粒子的压力扰动不超过 1 Pa 时，水平力差的最坏界由一次拟合的 0.190148 增至二次拟合的 0.548202 N/m。独立 SVD 系数与求解器实际达到的界一致。下一项在固定几何上检验限制外推放大倍数对解析误差与载荷扰动界的影响，再决定是否推进新的动态观察窗。[求解器](https://github.com/cxs503/TensorSPH/pull/1236) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/677)

### 终态气量分布、四壁力矩与有界圆柱压力

- Hysing 工况二每直径 16 格，240 个共同观测的最大净竖向壁面力差在 2.475 s 发生。上下壁分别贡献 +3.094811×10⁻⁷ 与 +4.127814×10⁻⁷ N/m，关于槽中心的合力矩差为 +4.564049×10⁻⁷ N。压力差取 SI 减换算单位并减空间均值。[求解器](https://github.com/cxs503/TensorFVM/pull/1565) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/680)
- 四网格 3 s 终态与三个独立参考分开评分。32 格气相分数平方误差中的反对称分量仅占 5.07%–5.17%；竖直一维搬运距离对 TP2D、FreeLIFE、MooNMD 分别为 3.717、14.646、3.146 mm。面积归一化后，位置积分和分位数积分独立核对。[求解器](https://github.com/cxs503/TensorFVM/pull/1563) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/678) · [求解器](https://github.com/cxs503/TensorFVM/pull/1564) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/679)
- 对同一 24 格 RT0 已解析曲率工况，Youngs 换为 LVIRA 将 MooNMD 的水平距离从 2.4210 降至 0.5808 mm，竖直距离却由 4.9233 增至 5.3408 mm。继续在重复验证的 24 格曲率候选上同时核对速度、裙部形状及两个方向的气量分布，再决定方法适用范围。[求解器](https://github.com/cxs503/TensorFVM/pull/1566) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/681)
- FSI2 35 s 圆柱压力检查点，二次拟合的可选压力增益上限取 2 时，最坏水平力差从 0.548202 降到 0.286659 N/m，解析二次场最大偏差为 1.15796 Pa。相同 240 步运动轨迹的阻力系数半幅从 82.841 降至 62.044，默认一次拟合为 42.140。这个短窗中的载荷灵敏度仍不足以验收长期物理阻力。[求解器](https://github.com/cxs503/TensorSPH/pull/1237) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/683)

### Hysing 一维参考下界与绝对残差界面重构

- 每直径 32 格，互补分裂通量计算对三组原始轮廓的竖直平均搬运距离为 7.1693 mm；由三组分位数中位数确定的最小可能均值为 4.5841 mm。可改善的余量为 2.5852 mm。水平方向相应为 1.6017、1.1730 和 0.4287 mm。各方向独立评分，分别保留原气量与单元面积积分。[求解器](https://github.com/cxs503/TensorFVM/pull/1567) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/684)
- 生产 PLIC 增加可选 lvira_l1，在有限候选的基础上，以加权中位数迭代减小混合单元 3×3 邻域内的绝对体积分数残差。验证涉及独立平面裁剪、镜像与两种扫掠次序。对三套 Hysing 终态轮廓作精确平移并逐格核对，在 32 格 FreeLIFE 上裙部气量误差从平方残差 LVIRA 的 21.0788 降到 13.4061 cm²。[求解器](https://github.com/cxs503/TensorFVM/pull/1568) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/685)
- 每直径 64 格的重复实验中，FreeLIFE 裙部误差依次为有限候选绝对残差 12.3174、平方残差 LVIRA 13.2681、迭代绝对残差 12.8415 cm²。MooNMD 参考下，三者分别为 12.3803、9.8332、12.4623 cm²。网格和外部轮廓会改变排序，保留 Youngs 默认值；下一项用独立 SI 和换算单位的 3 s 耦合轨迹量化速度、裙部与压力误差。[求解器](https://github.com/cxs503/TensorFVM/pull/1569) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/686)

### 绝对残差 LVIRA 的几何一致性与完整单位回归

- 初版在每直径 8 格的 Hysing 工况二中，从静止推进 3 s。三组公开参考的上升速度均值 RMS 偏差为 12.8565 mm/s，裙部平均对称差为 183.3495 cm²。SI 和换算单位各接受 775 与 774 步，终态最大去均值压差为 16.5057 Pa。[求解器](https://github.com/cxs503/TensorFVM/pull/1570) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/688)
- 冻结每直径 8、16、24、32 格的独立归档终态，检验气液互换、左右反射和网格转置。修正消除可辨识轴向的符号选择和数值中位区间的假分裂，具有非恒定八邻格的样本中最大法向差不超过 4.74×10⁻¹²。16 格一个仅有中心单元含气的 3×3 区域没有足够方向信息，全样本误差保留该例。[求解器](https://github.com/cxs503/TensorFVM/pull/1571) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/689)
- 对完整 3 s 轨迹作两次独立复算，修正后两套单位均接受 774 步，最大去均值压差降至 3.56230×10⁻⁵ Pa，最大气相分数差降至 3.90549×10⁻⁷。但速度 RMS 为 12.9494 mm/s，裙部平均面积差为 191.0307 cm²，两项物理误差均未优于初版。继续沿相同配置比较 16 格轨迹，独立检验速度与密度参考量对单位回归的影响。[求解器](https://github.com/cxs503/TensorFVM/pull/1572) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/691)

### Hysing 工况二的单位与压力投影，DH36 的承载区间

- **单位回归。** 每直径 8 格的初版绝对残差 LVIRA，在长度参考量固定为 0.5 m 时，将速度参考量从 0.5 改为 0.7 m/s，终态去均值最大压差从舍入量级升至 16.505715 Pa。对密度参考量 1000 和 1024 kg/m³ 都复现了这一变化。四个组合各重复两次。[benchmark](https://github.com/cxs503/TensorFVM/pull/1574) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/694)
- **局部气量。** 每直径 16 格的终态有一个孤立混合单元，含气 1.650309 mm²。单步四向输运验证了其守恒区间。另行规定三个重心后，用线性规划核对六种扫掠宽度的 36 个几何界端点。下一项物理验收仍以三组参考的整泡上升速度和裙部面积为准。[benchmark](https://github.com/cxs503/TensorFVM/pull/1573) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/693) · [benchmark](https://github.com/cxs503/TensorFVM/pull/1575) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/695)
- **压力投影。** 每直径 32 格、11895 个接受步，预测与投影的速度增量在后半程显著抵消。1.5–2.25 s 的平均速度对三组参考低 2.52131 mm/s，2.25–3 s 高 2.50824 mm/s。整段平均会掩盖偏差变号，后续网格比较应保留两个时窗。[benchmark](https://github.com/cxs503/TensorFVM/pull/1576) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/697)
- **钢板极限载荷。** DH36 三种板的子片弯矩控制均提高了可认证下界。0.75 × 2.4 m 板从 2.41819 提高到 2.43080 MPa，与独立运动学上界的间距占上界 23.3011%，仍是这三块板中最大的区间。四组虚功残差在各板上均低于 1.2×10⁻⁹ N。[benchmark](https://github.com/cxs503/TensorFEM/pull/1514) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/696)

### Hysing 重心位移与 FSI2 自由端压力的逐步复核

- Hysing 工况二，每直径 8 格，在 0.01–3 s 分别用重心差和气相速度积分求位移。LVIRA 法向修正使两者之差由 +7.4910 变为 +6.5789 mm，最大正差出现在 1.5–2.25 s。TP2D、FreeLIFE 与 MooNMD 原始数据自身的差介于 −10.3101 和 +0.2679 mm。每直径 32 格的加权曲率工况另行跨单位比对：在 3 s 整泡速度相差 1.02422×10⁻⁶ m/s，其中气相权重贡献 6.96243×10⁻⁷ m/s。两项试验的网格与重构方案不同。[benchmark](https://github.com/cxs503/TensorFVM/pull/1578) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/702) · [32 格单位归档](https://github.com/cxs503/TensorFVM/pull/1577) · [中文复算](https://github.com/cxs503/TensorAcademy/pull/700)
- Turek–Hron FSI2，从同一 35 s 检查点推进至 45 s，每分支 9615 步，两次独立重放完整通道一致。侧面积分与附加自由端压力的梁尖半幅分别为 40.33 和 42.15 mm，独立参考为 80.60 mm。两条轨迹均暂缓周期评分。整体系数升力半幅由 131.56 增至 148.42，独立参考为 4.684。[原始 benchmark](https://github.com/cxs503/TensorSPH/pull/1238) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/701)
- 同窗载荷功复核中，含端面压力的独立演化轨迹横向净功增加 0.077733 J/m，流向净功减少 0.194567 J/m。下一项验证应分别比较载荷强度、横向周期与振幅，单独匹配累计功不足以验收耦合响应。[benchmark](https://github.com/cxs503/TensorSPH/pull/1239) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/703)

### 共享物理时间步和孤立气泡的多步输运

- 每直径 8 格的修正版 LVIRA 保持原工况和参考量，改为每步采用两侧物理稳定上限的较小值。两侧均推进 774 步，3 s 去均值最大压差由独立时钟的 3.56230×10⁻⁵ Pa 变为共享时钟的 7.81387×10⁻⁵ Pa。共享时钟的最大物理时差为 7.55×10⁻¹⁵ s。这一网格的压力残差不能单靠同步时钟消除。[求解器](https://github.com/cxs503/TensorFVM/pull/1580) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/705)
- 16 格终态孤立气泡的规定平移中，居中圆盘在六个 Courant 数、四个方向均重现独立圆弓面积，但 C=0.25 的四个小步未送出气体；原平面重构则送出四格，解析位移为一格。整槽 8 格复算中，圆盘与原平面重构的上升速度 RMS 均为 12.9494 mm/s，裙部平均对称差均为 191.03 cm²。该局部模型保留为可选实验。[求解器](https://github.com/cxs503/TensorFVM/pull/1581) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/706) · [求解器](https://github.com/cxs503/TensorFVM/pull/1582) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/707)
- 改用逐格输运面积及两个一阶矩，向东、向南、对角线三种运动各拆为 1、2、4、8 步。最大重心偏差为 6.76×10⁻¹³ 格以内，但沿对角线分八步后，终态仍错置 1.18414 mm²，总气量为 1.65031 mm²。下一轮输运验收需同时比较重心轨迹、格内矩、逐格面积和整槽物理参考。[求解器](https://github.com/cxs503/TensorFVM/pull/1583) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/708)

### 网格加密揭示的单位误差与孤立圆盘的一阶矩重映射

- Hysing 工况二、修正法向的 LVIRA，从每直径 8 格加密到 16 格。两次独立复算均显示，相对 TP2D、FreeLIFE 和 MooNMD 均值的上升速度 RMS 偏差从 12.949444 降至 4.499738 mm/s，裙部平均对称差从 191.030726 降至 71.121267 cm²。相同两条 SI 与换算单位轨迹在终态的去均值最大压差却从 3.56230×10⁻⁵ 升至 7.44824 Pa。16 格两侧都接受了 3021 步。下一项比较保持网格和工况，分别检验共享时钟、速度及密度参考量与 SI 步长估算。[TensorFVM #1584](https://github.com/cxs503/TensorFVM/pull/1584) · [中文案例](https://github.com/cxs503/TensorAcademy/pull/710)
- 孤立小气泡的一阶矩重映射采用已知格内重心恢复等面积圆盘，分别积分跨面的气量与两个矢量分量，再变换到接收格坐标。60 组偏心圆弓与独立切片积分一致。每轴分八步对角平移时，与采用相同分扫顺序的原有一阶矩算法相比，终态错置气量从 64.90% 降至 38.76%。结果限于规定的周期平移，邻格也含气后仍有界面形状误差。[偏心圆弓](https://github.com/cxs503/TensorFVM/pull/1585) · [偏心圆弓教程](https://github.com/cxs503/TensorAcademy/pull/709) · [跨格输运](https://github.com/cxs503/TensorFVM/pull/1586) · [跨格输运教程](https://github.com/cxs503/TensorAcademy/pull/712)

### Hysing 工况二，每直径 8 格的独立物理步长取整

速度、长度、密度的参考量取 0.7 m/s、0.5 m、1000 kg/m³。两套单位分别把稳定上限换成物理秒，向下保留八位二进制有效数字。每个设置重跑两次，比对至 3 s 的轨迹、跨单位终态和三组独立物理参考评分。

| 量 | 原稳定步长 | 八位取整 |
|---|---:|---:|
| SI / 换算步数 | 774 / 774 | 776 / 776 |
| 终态去均值最大压差 (Pa) | 3.5622986e-05 | 7.7819478e-06 |
| 对三组参考均值的上升速度 RMS (mm/s) | 12.949444 | 13.198651 |
| 裙部平均对称差面积 (cm²) | 191.03073 | 186.77009 |

[求解器案例、完整轨迹和复现命令](https://github.com/cxs503/TensorFVM/pull/1588) · [中文教程和复算练习](https://github.com/cxs503/TensorAcademy/pull/714)

### 每直径 16 格的 Hysing 工况二，共享时间步的对照试验

保持修正法向的 LVIRA、网格与物性不变。每步将 SI 与换算单位各自给出的稳定上限还原成秒并取较小值，两套流场独立推进至 3 s，完成 3021 步。两次重算的全部采样值和终态逐字节一致。

| 终态单位回归量 | 各自选步 | 共享物理步长 |
|---|---:|---:|
| 去均值最大压差 (Pa) | 7.4482421 | 0.00014161499 |
| 最大液相分数差 | 0.016838018 | 3.0742643e-07 |

共享步长明显缩小跨单位残差，但这套诊断需要同时读取两份场的稳定上限。下一项检验两份场分别估算及取整步长时的单位残差，并用三组公开参考核对速度和裙部轮廓。

[求解器复现](https://github.com/cxs503/TensorFVM/pull/1589) · [中文采样练习](https://github.com/cxs503/TensorAcademy/pull/716)

### Hysing 工况二按相同形心高度对照速度和到达时间

整槽 LVIRA 的每直径 8 格原步长结果在形心首次经过 1.0 m 时，比三组数值参考慢 15.15–25.40 mm/s。加密至每直径 16 格，速度进入三组参考范围，但比各组提前 11.74–44.62 ms 到达。到 1.1 m 处，16 格计算仍提前 18.59–71.01 ms。下一档网格应同时核对到达时刻与速度，以检验累计位移偏差。案例以四个固定高度、每组原生时间节点的线性插值为判据，归档 36 对逐组误差。

[求解器与回归](https://github.com/cxs503/TensorFVM/pull/1590) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/717)

### Hysing 工况二，每直径 32 格的守恒初值扰动

在保持气体面积和按格中心计的一阶矩不变时，对四个对称混合单元的液相分数各改变一个双精度浮点间距（5.5511×10⁻¹⁷）。原解与扰动解都使用 SI、Youngs 输运和独立稳定时间步，分别进行两次复算。三秒时的场敏感性如下。

| 曲率权重 | 最大液相分数差 | 去均值最大压差 (Pa) | 相同初态跨单位最大压差 (Pa) |
|---|---:|---:|---:|
| 已解析供体 | 0.722676 | 259.134 | 257.887 |
| 界面长度 | 0.171077 | 126.6445 | 126.181 |

压力参考量为 490 Pa。两种扰动下的压力差量级接近，单个终态仍无法归因。保留相同扰动和独立三秒推进，用粗网格先检验稳定步长取整对同单位初值对照及跨单位对照的影响，再检查该结论能否随网格加密保持。[求解器复现](https://github.com/cxs503/TensorFVM/pull/1591) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/718)

### 每直径 8 格，八位步长取整与初值敏感性

Hysing 工况二的修正法向 LVIRA 在固定 SI 单位下，比较四格守恒扰动前后的终态。取整前后，两套实验的去均值最大压差（Pa）如下。

| 压差来源 | 原步长 | 物理秒中向下保留八位 |
|---|---:|---:|
| 相同单位、四格初值扰动 | 6.0983474e-05 | 5.2182172e-05 |
| 相同初态、独立单位制 | 3.5622986e-05 | 7.7819478e-06 |

两份扰动实验独立复算，原 Youngs 粗网格回归也与历史归档逐字节一致。验收应分别考察初值敏感性、单位换算和对三组参考的物理偏差。[求解器案例](https://github.com/cxs503/TensorFVM/pull/1593) · [中文教程](https://github.com/cxs503/TensorAcademy/pull/721)

### Hysing 工况二，每直径 16 格的独立物理步长取整

速度、长度、密度的参考量取 0.7 m/s、0.5 m、1000 kg/m³。两套单位分别把稳定上限换成物理秒，向下保留八位二进制有效数字。每个设置重跑两次，比对至 3 s 的轨迹、跨单位终态和三组独立物理参考评分。

| 量 | 原稳定步长 | 八位取整 |
|---|---:|---:|
| SI / 换算步数 | 3021 / 3021 | 3030 / 3030 |
| 终态去均值最大压差 (Pa) | 7.4482421 | 7.1181393 |
| 对三组参考均值的上升速度 RMS (mm/s) | 4.4997378 | 4.5029904 |
| 裙部平均对称差面积 (cm²) | 71.121267 | 71.146248 |

[求解器案例、完整轨迹和复现命令](https://github.com/cxs503/TensorFVM/pull/1595) · [中文教程和复算练习](https://github.com/cxs503/TensorAcademy/pull/723)
