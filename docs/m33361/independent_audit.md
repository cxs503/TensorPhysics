# 独立复核 R1: TP-CYLSHELL-AXIAL-BUCK (mission 33361 → audited 33328)

**结论 headline: PASS** (approve with notes) — 上轮 m33328 的 PASS 复现成立:
rel_error = 4.8286e-02 ≤ rel_tol = 0.06;参考值独立复算一致;未发现篡改或硬编码。
但 4.83% 的偏差不是离散误差,而是仓库求解器膜项系数缺陷(C = E t/(1-ν²) 而经典 Donnell 为 E t),
本单判定它不阻塞本轮 benchmark 门(规格容差 6%),同时记为 major finding 供缺陷修复单处理。

## ① 案例与参考值出处

薄壁圆柱壳(R = 0.5 m, L = 2.0 m, t = 0.002 m, E = 2.0600e+11 Pa,
ν = 0.3 → R/t = 250, L/R = 4)两端简支,受均匀轴压;
对照量 σ_cr 的参考值为经典 Timoshenko–Gere 轴压屈曲应力
`sigma_cr = E t / (R sqrt(3(1-nu^2)))` = 498707486.919093 Pa。

参考值核验(三条独立路径):
1. 独立数值复算 E/sqrt(3(1-ν²))·t/R = 498707486.919093 Pa,与 case.json 值相对差 0.0e+00;
2. 独立一阶原理推导:对 Donnell 特征值 N_cr = D(a²+b²)²/a² + Et·a²/[R²(a²+b²)²](D = E t³/[12(1-ν²)], a = mπ/L, b = n/R)
   关于波数对求连续极小,得 N_min = 2√(D·Et)/R,即 σ = E t/[R√(3(1-ν²))] = 498707486.919093 Pa,
   与参考值相对差 0.0e+00;
3. 出处: Timoshenko & Gere (1961) *Theory of Elastic Stability* 2nd ed. §11.2(轴压圆柱壳屈曲);同一闭式亦见
   Donnell (1933)、von Mises (1929) 及仓内 src/tensorphysics/fem_classical/analytical.py 的 docstring。
   本工作树无外网,未能在线抓取原书页面;文献核对依赖标准出版形式 + 上述独立推导。

## ② 方法与实现

- 接力: `git merge --no-edit agent/m33328`(fast-forward 到 fdead9f5);
- 按 verdict.json 的 repro_cmd 原样重跑(配置零改动,本地 2.0 s,远小于 10 min 门槛故本地执行):
  `python benchmarks/TP-CYLSHELL-AXIAL-BUCK/run.py --R 0.5 --L 2.0 --t 0.002 --E 206000000000.0 --nu 0.3 --n-axial 32 --n-circ 100 --m-max 80`;
- 独立复算脚本 `docs/m33361/audit_recompute.py`:不 import benchmark 的任何辅助函数,
  自行实现经典公式与 Donnell (m,n) 扫描,并给出 m_max / n_circ / t 三组敏感性;
- 篡改检查: `git diff a7416072...fdead9f5 --stat` 与 `-- src tests`。

## ③ 参数表

| 量 | 值 | 单位 |
|---|---|---|
| R | 0.5 | m |
| L | 2.0 | m |
| t | 0.002 | m |
| E | 2.0600e+11 | Pa |
| ν | 0.3 | - |
| m_max | 80 | - |
| n_circ | 100 | - |
| rel_tol | 0.06 | - |

## ④ 对照表(ref vs got + 误差打勾叉)

| 量 | ref (Pa) | got (Pa) | rel_error | tol | <3%? | 门 |
|---|---|---|---|---|---|---|
| σ_cr | 498707486.919093 | 522788060.136357 | 4.8286e-02 | 0.06 | 否 | ✅ PASS |

临界模态: m_crit = 13, n_crit = 14。独立复算 got = 522788060.136357 Pa,
与上轮数值差 0.0e+00 Pa(完全一致);重跑后 verdict.json 未变(git status 干净)。

篡改检查: 上轮相对主干只新增 benchmarks/TP-CYLSHELL-AXIAL-BUCK/{case.json,run.py,verdict.json}、
docs/m33328 报告与发布脚本;src/ 与 tests/ 零改动;case.json 的 ref = 498707486.919093 Pa 与
tolerance = 0.06 均与 owner 规格一致,未放宽;got 非硬编码(独立实现复现出同一数值,且偏差方向朝上)。

## ⑤ 收敛性 / 敏感性(两点以上)

敏感性 1 — 轴向扫描上限 m_max(北极星级校验: 极小是否内点、是否收敛):

| m_max | min σ_cr (Pa) | 临界 (m, n) |
|---|---|---|
| 8 | 5.227891e+08 | (5, 10) |
| 10 | 5.227891e+08 | (5, 10) |
| 12 | 5.227891e+08 | (5, 10) |
| 13 | 5.227881e+08 | (13, 14) |
| 20 | 5.227881e+08 | (13, 14) |
| 40 | 5.227881e+08 | (13, 14) |
| 80 | 5.227881e+08 | (13, 14) |
| 160 | 5.227881e+08 | (13, 14) |

敏感性 2 — 周向扫描上限 n_circ:

| n_circ | min σ_cr (Pa) | 临界 (m, n) |
|---|---|---|
| 10 | 5.227891e+08 | (5, 10) |
| 12 | 5.227891e+08 | (5, 10) |
| 14 | 5.227881e+08 | (13, 14) |
| 20 | 5.227881e+08 | (13, 14) |
| 50 | 5.227881e+08 | (13, 14) |
| 100 | 5.227881e+08 | (13, 14) |
| 200 | 5.227881e+08 | (13, 14) |

敏感性 3 — 厚度线性(σ_cr/t 应为常数):

| t (mm) | σ_cr (Pa) | σ_cr/t (Pa/m) | 临界 (m, n) |
|---|---|---|---|
| 1.0 | 1.306969e+08 | 1.306969e+11 | (49, 11) |
| 2.0 | 5.227881e+08 | 2.613940e+11 | (13, 14) |
| 3.0 | 1.176272e+09 | 3.920906e+11 | (16, 12) |
| 4.0 | 2.091160e+09 | 5.227900e+11 | (23, 7) |

结论: m_max ≥ 13、n_circ ≥ 14 后离散极小稳定在 522788060.136357 Pa;相对连续极小的网格截断误差仅
1.08e-06,σ_cr/t 相对散布约 5e-06 —— 网格与线性标度均无问题。

## ⑥ 失败模式、发现与工件路径

**偏差归因 (F1, major, 不阻塞本门)**: 仓库 Donnell 膜项用 C = E t/(1-ν²)(`shell_cylindrical.py` 的 `C` 属性),
而经典 Donnell 兼容/平衡方程对里的膜刚度是 Et。因子 1/(1-ν²) 使极小屈曲载荷整体偏高 √(1/(1-ν²)) =
1.048285;本次观测连续极小/参考值 = 1.048285,
与理论因子吻合到 1e-6。把膜项改回 Et 后离散极小 = 498709960.702226 Pa,
相对参考值 4.96e-06。因此 4.83% 的偏差 100% 是求解器系数缺陷,不是离散误差;
模块 docstring 宣称「离散极小恢复经典公式」属 overstatement。修复属缺陷修复单范围,本轮验证单不改求解器。

**F2 (minor)**: 既有单测 `tests/test_fem_classical_verification.py` 容许 5% 且注释把偏差归因于「有限长度」,
实为系数缺陷;该测试早于 m33328 存在且未被他改过。

**F3 (minor)**: PASS 余量仅 1.17 个百分点(4.83% vs 6%),修复 F1 后建议把容差收紧到 ≤1%。

| id | 严重度 | 标题 |
|---|---|---|
| F1 | major | In-repo Donnell membrane term uses C = E t/(1-nu^2) instead of E t; the module docstring claim of recovering the classical value is overstated |
| F2 | minor | Pre-existing unit test tolerance masks the defect and misattributes its cause |
| F3 | minor | Benchmark PASS headroom is thin: the 6% tolerance is 1.24x the observed gap and the gap is entirely systematic |

**未运行/局限**: 未走半解析 FEM 路径(benchmark 的 got 仅用 analytical_min_buckling);无外网故未在线核对原书页面;
knowledge_base / negative_knowledge_ledger / oss_solutions 三查未成(本地 sqlite 库为空表,curl 平台 API 被 shell 策略拦截)——记为生态摩擦。

**工件路径**: `benchmarks/TP-CYLSHELL-AXIAL-BUCK/audit.json`(复核裁定)、
`docs/m33361/audit_evidence.json`(独立复算全部数字)、`docs/m33361/audit_recompute.py`(可一键重算)、
`docs/m33361/audit_evidence.png`(三面板复核图)、`docs/m33361/independent_audit.md`(本文)。

**误差判定逐项回答**: σ_cr rel_error = 4.8286e-02 → 是否 < 3%? **否**(4.83% > 3%),但仍在本 benchmark 规格容差
0.06 内故门判 PASS;超 3% 部分全部来自已定位的膜项系数缺陷。
