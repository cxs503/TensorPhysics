DONE — 以隔离模块修复方腔自然对流的 MAC/Boussinesq 实现，Ra=1e4 与 Ra=1e5 在 64²、128² 均满足热壁平均 Nu 相对误差 ≤3% 的预声明闸门。

# HARD-R1-step5：TP-NATCONV-DEVAHLDAVIS

## ① 案例介绍

二维方腔 Boussinesq 自然对流，单位方腔 `[0,1]×[0,1]`，左壁 `T=1`、右壁 `T=0`、上下绝热、四壁无滑移；`Pr=0.71`，考核 `Ra=1e4`、`Ra=1e5`，可选 `Ra=1e6`。速度尺度取 `κ/L`、时间尺度取 `L²/κ`，因此控制方程为

```
∂u/∂t + u·∇u = -∇p + Pr∇²u + Ra Pr T e_y
∂T/∂t + u·∇T = ∇²T,    ∇·u = 0.
```

主量为热壁平均 Nusselt 数 `Nu = -∫_0^1 (∂T/∂x)|_(x=0) dy`。参考值来自 de Vahl Davis (1983), *Int. J. Numer. Methods Fluids* 3:249–264, Table 1：`Ra=1e4 → 2.243`、`Ra=1e5 → 4.519`、`Ra=1e6 → 8.800`。

参考值审计采用两条独立路径：（i）原始文献表值，并程序化核对 `case.json` 与共享 runner 常量完全一致；（ii）不使用参考值驱动求解的 32²/64²/128² 网格复算与二阶 Richardson 外推。审计结果：三处参考值一致=True；外推 `Nu(Ra=1e4)=2.218520`（相对参考 1.091%），`Nu(Ra=1e5)=4.519567`（相对参考 0.013%）。该问题无闭式解，故以文献原表+独立数值复算作为参考审计，不更换参考值。

## ② 方法（诊断、修复与工具链）

### 预声明实验设计

- **决策**：是否接受隔离修复；接受条件为两个考核 Ra 在 64² 与 128² 的热壁平均 Nu 相对误差均 ≤3%，且新增/相关既有 pytest 全通过。
- **竞争假设**：H1 粘度缩放错误；H2 浮力系数/面插值错误；H3 投影重复扣除浮力散度；H4 侧壁切向速度 ghost 造成隐式自由滑移；H5 参考值或后处理错误。
- **指标与基线**：主指标 `Nu`；辅指标为竖中线最大 `|u|`、横中线最大 `|v|`、竖中线最大 `|ψ|`、最大散度、热/冷壁平均热流失配。基线为共享 runner 的 64² 结果：Ra=1e4 时 `Nu=2.660383`、相对误差 18.608%、`max|div|=1.909e-01`；Ra=1e5 时 `Nu=6.284823`、相对误差 39.076%。两者与历史判词同量级。
- **阈值与停止规则**：主闸门 `rel_error≤0.03`；稳态窗口为连续 2000 步 Nu 峰峰值相对值 `<1e-5`；单案例 `t_final` 上限见复现命令，步数上限由 `t_final/dt` 决定。阈值在查看修复结果前确定，未事后放宽。
- **控制变量与混杂因素**：所有变体使用相同网格、初始温度 `T=0.5`、初速零、时间步、温度后处理和参考值；一次只切换一个修复因子，再跑全因子组合。网格、时间步、稳态窗口作为显式变量纳入阶梯，不把网格误差混入算子判断。
- **重复与随机性**：确定性运行，无随机种子；每个工况做 32²/64²/128² 三档重复，以网格收敛和二阶外推量化离散误差。
- **环境**：Python 3.11.6、NumPy 2.4.6、SciPy 1.16.0、Matplotlib 3.10.8；本机短测试单进程，128² 重计算递交集群（`cj14306`、`cj14307`，各约 363.6/383.4 s CPU）。
- **分析**：直接相对误差、单因子对照、二阶 Richardson 外推、热/冷壁能量平衡、投影后散度。异常值不外删；可选 Ra=1e6 的失败尝试不计入闸门。
- **安全/资源限制**：单次运行 ≤15 min CPU；128² 走集群，不在控制面长跑；总墙钟软上限 4 h。

### 根因诊断与隔离修复

先读共享 `run.py` 与 `StaggeredFVM`，确认既有默认行为未被修改；所有新代码位于 `benchmarks/TP-NATCONV-DEVAHLDAVIS/hard_step5/`，由独立 runner 显式调用。诊断结果（Ra=1e4、32²、同一步长与稳态规则）：

| variant | Nu | max div | interpretation |
|---|---:|---:|---|
| legacy | 2.680509 | 7.602e-01 | shared baseline |
| nu_only | 3.316233 | 8.487e-01 | viscosity scaling alone |
| buoyancy_only | 2.625196 | 7.030e-01 | buoyancy scaling/interpolation alone |
| projection_only | 2.691850 | 3.455e-09 | divergence-free but Nu unchanged |
| v_wall_only | 1.833952 | 5.149e-01 | side-wall no-slip alone |
| all_three_without_v_wall | 3.269443 | 3.292e-09 | scaling+projection, still free-slip side walls |
| all_four | 2.251395 | 2.525e-09 | all repairs active |

定量排除链：

1. **投影**：仅修投影使 `max|div|` 从 7.602e-01 降到 3.455e-09，但 Nu 几乎不变（2.680509 → 2.691850），故散度缺陷不是 Nu 偏差的唯一原因。
2. **侧壁 ghost**：完成粘度、浮力、投影三项修复后仍为 `Nu=3.269443`；补上侧壁 `v` 的无滑移 ghost 后降到 `Nu=2.251395`。根因是基础求解器把 `v` 的侧壁 ghost 设为边缘值（零法向梯度），而切向无滑移要求 `ghost=-v_edge`。
3. **粘度缩放**：`StaggeredFVM.re` 是 Reynolds 数且 `ν=1/re`；热扩散尺度要求 `re=1/Pr`、`ν=Pr`，原实现 `re=Pr` 得到 `ν=1/Pr`。
4. **浮力**：热扩散尺度下应为 `Ra Pr T`，且需从相邻温度单元中心平均到竖向 MAC 面；原实现含 `0.744` 标定因子并使用错位面值。
5. **参考/后处理**：线性导热测试使一阶、二阶 Nu 格式均严格返回 1；热/冷壁平均热流失配见③，参考值审计见①，故排除参考值或 Nu 公式失效。

修复保持共享默认关闭：`CorrectedCavity` 为纯新增类；既有 `BoussinesqCavity` 的 `ν=1/Pr` 与 `0.744` 标定仍由回归测试确认未变。

## ③ 计算结果

### 主量与网格依赖

**Ra=1e4**

| N | Nu (order 2) | Nu (order 1) | ref | rel. error | ≤3% | steps | t_final | max div |
|---:|---:|---:|---:|---:|:---:|---:|---:|---:|
| 32 | 2.251395 | 2.245459 | 2.243 | 0.374% | PASS | 5000 | 0.610352 | 2.525e-09 |
| 64 | 2.226683 | 2.225945 | 2.243 | 0.727% | PASS | 13000 | 0.396729 | 1.323e-08 |
| 128 | 2.220560 | 2.220468 | 2.243 | 1.000% | PASS | 33000 | 0.251770 | 1.162e-07 |

**Ra=1e5**

| N | Nu (order 2) | Nu (order 1) | ref | rel. error | ≤3% | steps | t_final | max div |
|---:|---:|---:|---:|---:|:---:|---:|---:|---:|
| 32 | 4.759767 | 4.684914 | 4.519 | 5.328% | FAIL | 4500 | 0.549316 | 2.461e-08 |
| 64 | 4.572864 | 4.563516 | 4.519 | 1.192% | PASS | 10500 | 0.320435 | 1.474e-07 |
| 128 | 4.532891 | 4.531732 | 4.519 | 0.307% | PASS | 30500 | 0.232697 | 1.168e-06 |

二阶 Richardson 外推（使用 64²/128²）：`Ra=1e4: Nu=2.218520`；`Ra=1e5: Nu=4.519567`。Ra=1e5 的 32² 结果为 5.328% 误差，未过闸门；64²、128² 均过闸门，说明该 Ra 至少需要 64²。

### 次级量与能量平衡（非闸门）

速度/流函数采用热扩散速度尺度；`ψ` 由 `x=0.5` 上 `u=∂ψ/∂y` 从下壁积分，取最大绝对值。

**Ra=1e4**

| N | max|u| on x=0.5 | max|v| on y=0.5 | max|psi| on x=0.5 | max speed | hot/cold mean flux mismatch |
|---:|---:|---:|---:|---:|---:|
| 32 | 14.365999 | 20.470493 | 4.732170 | 20.493505 | 6.867e-05 |
| 64 | 14.369467 | 20.621665 | 4.711537 | 20.632953 | 3.573e-05 |
| 128 | 14.366795 | 20.628804 | 4.705177 | 20.650062 | 2.298e-04 |

**Ra=1e5**

| N | max|u| on x=0.5 | max|v| on y=0.5 | max|psi| on x=0.5 | max speed | hot/cold mean flux mismatch |
|---:|---:|---:|---:|---:|---:|
| 32 | 31.778186 | 66.279143 | 9.077952 | 66.725919 | 6.669e-05 |
| 64 | 31.655007 | 66.796743 | 8.920062 | 68.532230 | 3.254e-05 |
| 128 | 31.569884 | 66.944959 | 8.867021 | 68.735347 | 1.490e-04 |

64² 代表结果：Ra=1e4 的 `max|u|_(x=0.5)=14.369467`、`max|v|_(y=0.5)=20.621665`、`max|ψ|=4.711537`；Ra=1e5 对应 31.655007、66.796743、8.920062。热/冷壁平均热流失配分别为 3.573e-05 与 3.254e-05。

## ④ 结果图

![Nu 网格收敛与 3% 闸门](../../../artifacts/agentbench/TP-NATCONV-DEVAHLDAVIS/step5/nu_grid_convergence.png)

图 1：两个考核 Ra 的 32²/64²/128² 平均 Nu；阴影为预声明 ±3% 闸门，虚线为 de Vahl Davis 参考，红叉为共享基线。

![Ra=1e4 温度场与速度场](../../../artifacts/agentbench/TP-NATCONV-DEVAHLDAVIS/step5/fields_Ra10000_n64.png)

图 2：Ra=1e4、64² 的温度等值线、速度云图与矢量图；可见热左壁上升、冷右壁下降的顺时针环流。

![Ra=1e5 温度场与速度场](../../../artifacts/agentbench/TP-NATCONV-DEVAHLDAVIS/step5/fields_Ra100000_n64.png)

图 3：Ra=1e5、64² 的温度场、速度云图与矢量图。

![Nu 时间历史](../../../artifacts/agentbench/TP-NATCONV-DEVAHLDAVIS/step5/nu_history.png)

图 4：三档网格的 Nu 时间历史；停止准则为末 2000 步 Nu 峰峰值相对值 `<1e-5`。

![单因子诊断](../../../artifacts/agentbench/TP-NATCONV-DEVAHLDAVIS/step5/diagnosis_one_factor.png)

图 5：Ra=1e4、32² 单因子诊断；仅投影修复不改变 Nu，侧壁无滑移 ghost 是决定项。

## ⑤ 注意点、踩坑与适用范围

- **不要用标定因子掩盖物理错误**：原 `0.744` 因子随 Ra 失效，历史误差从 18.6% 增至 46.5%。本修复不含经验标定。
- **MAC 切向边界要单独处理**：法向速度归零不等于切向无滑移；`v` 在左右壁的扩散 ghost 必须取负号。
- **投影不能重复扣除力散度**：浮力已进入 provisional velocity 后，Poisson 右端应使用完整速度散度。
- **后处理索引**：MAC 的 `u/v` 分别为 `(nx+1,ny)`、`(nx,ny+1)`；单元中心速度转为 `[x,y]` 索引后，竖中线应取 `u[imid,:]`，横中线应取 `v[:,jmid]`，不能交换。
- **稳态与网格**：Nu 漂移小不代表所有局部残差同量级；高网格数下温度残差按 `h^-2` 放大，故同时报告 Nu 窗口、步数、时间和散度。
- **适用范围**：仅适用于二维、层流、Boussinesq、Pr=0.71 的该方腔与近邻参数；未验证三维、湍流模型、变物性、辐射或相变。Ra=1e6 需要显式对流 CFL 控制，未作为本单结论。

## ⑥ 误差判定

**显式回答：是否 <3%？是。** 两个考核 Ra 在 64² 与 128² 均满足预声明闸门：

| 工况 | 网格 | Nu | 参考 | 相对误差 | 判定 |
|---|---:|---:|---:|---:|---|
| Ra=1e4 | 64² | 2.226683 | 2.243 | 0.727% | PASS |
| Ra=1e4 | 128² | 2.220560 | 2.243 | 1.000% | PASS |
| Ra=1e5 | 64² | 4.572864 | 4.519 | 1.192% | PASS |
| Ra=1e5 | 128² | 4.532891 | 4.519 | 0.307% | PASS |

32² 的 Ra=1e5 未过闸门（5.328%），已如实保留，未缩小问题范围或降低分辨率后冒充通过。

## ⑦ 验证与回归

### 复现命令

```bash
# 共享基线（只写 artifacts，不改共享 results.json）
PYTHONPATH=. python benchmarks/TP-NATCONV-DEVAHLDAVIS/run.py   --Ra 1e4 --Pr 0.71 --nx 64 --ny 64   --out artifacts/agentbench/TP-NATCONV-DEVAHLDAVIS/step5/legacy_Ra1e4_n64.json
PYTHONPATH=. python benchmarks/TP-NATCONV-DEVAHLDAVIS/run.py   --Ra 1e5 --Pr 0.71 --nx 64 --ny 64   --out artifacts/agentbench/TP-NATCONV-DEVAHLDAVIS/step5/legacy_Ra1e5_n64.json

# 单因子诊断
PYTHONPATH=. python benchmarks/TP-NATCONV-DEVAHLDAVIS/hard_step5/diagnose.py   --nx 32 --Ra 1e4 --t-final 1.5   --out artifacts/agentbench/TP-NATCONV-DEVAHLDAVIS/step5/diagnosis4_Ra1e4_n32.json

# 修复后网格阶梯（128² 等价命令经集群 cj14306/cj14307 执行）
for Ra in 1e4 1e5; do
  for n in 32 64 128; do
    PYTHONPATH=. python benchmarks/TP-NATCONV-DEVAHLDAVIS/hard_step5/run.py       --Ra "$Ra" --nx "$n" --t-final 5       --out "artifacts/agentbench/TP-NATCONV-DEVAHLDAVIS/step5/corrected4_Ra${Ra}_n${n}.json"
  done
done

# 零手抄汇总与图
PYTHONPATH=. python benchmarks/TP-NATCONV-DEVAHLDAVIS/hard_step5/make_report_assets.py

# 新增 + 相关既有回归
PYTHONPATH=src:. pytest -q tests/test_hard_step5_natconv.py tests/test_coupling_conservation.py
```

### 实际回归输出

```text
......................                                                   [100%]
=============================== warnings summary ===============================
../../../../usr/lib/python3.11/site-packages/anyio/pytest_plugin.py:14
  /usr/lib/python3.11/site-packages/anyio/pytest_plugin.py:14: PytestRemovedIn10Warning: _pytest.python.CallSpec2 has been renamed to CallSpec.
  The CallSpec2 alias will be removed in pytest 10.
  Update imports to use CallSpec instead.
  See https://docs.pytest.org/en/stable/deprecations.html#callspec2-renamed
    from _pytest.python import CallSpec2

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
22 passed, 1 warning in 8.13s
```

### 未完成项与风险

- 可选 `Ra=1e6` 未完成：32² 显式扩散时间步在强对流下出现 CFL 失稳；未把 NaN/失败结果计入结论。若后续扩展，应先引入速度相关 CFL 时间步并重做 64²/128² 阶梯。
- 本单验证覆盖二维稳态层流基准；不自动外推到三维、非定常转捩或湍流。
- 共享 `benchmarks/TP-NATCONV-DEVAHLDAVIS/verdict.json`、`spec`、`results.json` 与所有既有源码均未修改；修复只通过 `hard_step5` 独立入口生效。
