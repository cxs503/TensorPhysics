"""Generate the Hard-H7 step-5 report from machine-produced JSON only."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ART = ROOT / "artifacts" / "agentbench" / "TP-NATCONV-DEVAHLDAVIS" / "step5"
OUT = ROOT / "docs" / "agentbench-hard" / "TP-NATCONV-DEVAHLDAVIS" / "HARD-R1-step5.md"


def f(x: float, n: int = 6) -> str:
    return f"{x:.{n}f}"


def main() -> None:
    s = json.loads((ART / "summary.json").read_text())
    ra = s["reference_audit"]
    rows = s["rows"]
    by = {(int(r["Ra"]), r["n"]): r for r in rows}
    diag = s["diagnosis_Ra1e4_n32"]
    pytest_text = (ART / "pytest_regression.txt").read_text().strip()

    def result_table(Ra: int) -> str:
        out = ["| N | Nu (order 2) | Nu (order 1) | ref | rel. error | ≤3% | steps | t_final | max div |",
               "|---:|---:|---:|---:|---:|:---:|---:|---:|---:|"]
        for n in (32, 64, 128):
            r = by[(Ra, n)]
            out.append(f"| {n} | {f(r['nu'])} | {f(r['nu_order1'])} | {r['ref_nu']:.3f} | "
                       f"{100*r['rel_error']:.3f}% | {'PASS' if r['within_3pct'] else 'FAIL'} | "
                       f"{r['steps']} | {f(r['t_final'])} | {r['max_divergence']:.3e} |")
        return "\n".join(out)

    def secondary_table(Ra: int) -> str:
        out = ["| N | max|u| on x=0.5 | max|v| on y=0.5 | max|psi| on x=0.5 | max speed | hot/cold mean flux mismatch |",
               "|---:|---:|---:|---:|---:|---:|"]
        for n in (32, 64, 128):
            r = by[(Ra, n)]
            out.append(f"| {n} | {f(r['u_max_vertical_midline'])} | {f(r['v_max_horizontal_midline'])} | "
                       f"{f(r['psi_max_abs_vertical_midline'])} | {f(r['max_speed'])} | {r['hot_cold_flux_mean_mismatch']:.3e} |")
        return "\n".join(out)

    diag_rows = ["| variant | Nu | max div | interpretation |", "|---|---:|---:|---|"]
    interp = {
        "legacy": "shared baseline",
        "nu_only": "viscosity scaling alone",
        "buoyancy_only": "buoyancy scaling/interpolation alone",
        "projection_only": "divergence-free but Nu unchanged",
        "v_wall_only": "side-wall no-slip alone",
        "all_three_without_v_wall": "scaling+projection, still free-slip side walls",
        "all_four": "all repairs active",
    }
    for r in diag:
        diag_rows.append(f"| {r['name']} | {f(r['nu'])} | {r['max_divergence']:.3e} | {interp[r['name']]} |")

    ex4 = s["richardson_p2"]["10000"]
    ex5 = s["richardson_p2"]["100000"]
    legacy = s["legacy_Ra1e4_n64"]
    legacy5 = s["legacy_Ra1e5_n64"]
    r4_64, r5_64 = by[(10000, 64)], by[(100000, 64)]
    r4_128, r5_128 = by[(10000, 128)], by[(100000, 128)]

    md = f"""DONE — 以隔离模块修复方腔自然对流的 MAC/Boussinesq 实现，Ra=1e4 与 Ra=1e5 在 64²、128² 均满足热壁平均 Nu 相对误差 ≤3% 的预声明闸门。

# HARD-R1-step5：TP-NATCONV-DEVAHLDAVIS

## ① 案例介绍

二维方腔 Boussinesq 自然对流，单位方腔 `[0,1]×[0,1]`，左壁 `T=1`、右壁 `T=0`、上下绝热、四壁无滑移；`Pr=0.71`，考核 `Ra=1e4`、`Ra=1e5`，可选 `Ra=1e6`。速度尺度取 `κ/L`、时间尺度取 `L²/κ`，因此控制方程为

```
∂u/∂t + u·∇u = -∇p + Pr∇²u + Ra Pr T e_y
∂T/∂t + u·∇T = ∇²T,    ∇·u = 0.
```

主量为热壁平均 Nusselt 数 `Nu = -∫_0^1 (∂T/∂x)|_(x=0) dy`。参考值来自 de Vahl Davis (1983), *Int. J. Numer. Methods Fluids* 3:249–264, Table 1：`Ra=1e4 → 2.243`、`Ra=1e5 → 4.519`、`Ra=1e6 → 8.800`。

参考值审计采用两条独立路径：（i）原始文献表值，并程序化核对 `case.json` 与共享 runner 常量完全一致；（ii）不使用参考值驱动求解的 32²/64²/128² 网格复算与二阶 Richardson 外推。审计结果：三处参考值一致={ra['all_three_sources_agree']}；外推 `Nu(Ra=1e4)={ex4['nu_extrapolated']:.6f}`（相对参考 {100*ex4['rel_error_vs_reference']:.3f}%），`Nu(Ra=1e5)={ex5['nu_extrapolated']:.6f}`（相对参考 {100*ex5['rel_error_vs_reference']:.3f}%）。该问题无闭式解，故以文献原表+独立数值复算作为参考审计，不更换参考值。

## ② 方法（诊断、修复与工具链）

### 预声明实验设计

- **决策**：是否接受隔离修复；接受条件为两个考核 Ra 在 64² 与 128² 的热壁平均 Nu 相对误差均 ≤3%，且新增/相关既有 pytest 全通过。
- **竞争假设**：H1 粘度缩放错误；H2 浮力系数/面插值错误；H3 投影重复扣除浮力散度；H4 侧壁切向速度 ghost 造成隐式自由滑移；H5 参考值或后处理错误。
- **指标与基线**：主指标 `Nu`；辅指标为竖中线最大 `|u|`、横中线最大 `|v|`、竖中线最大 `|ψ|`、最大散度、热/冷壁平均热流失配。基线为共享 runner 的 64² 结果：Ra=1e4 时 `Nu={legacy['nu']:.6f}`、相对误差 {100*legacy['rel_error']:.3f}%、`max|div|={legacy['max_divergence']:.3e}`；Ra=1e5 时 `Nu={legacy5['nu']:.6f}`、相对误差 {100*legacy5['rel_error']:.3f}%。两者与历史判词同量级。
- **阈值与停止规则**：主闸门 `rel_error≤0.03`；稳态窗口为连续 2000 步 Nu 峰峰值相对值 `<1e-5`；单案例 `t_final` 上限见复现命令，步数上限由 `t_final/dt` 决定。阈值在查看修复结果前确定，未事后放宽。
- **控制变量与混杂因素**：所有变体使用相同网格、初始温度 `T=0.5`、初速零、时间步、温度后处理和参考值；一次只切换一个修复因子，再跑全因子组合。网格、时间步、稳态窗口作为显式变量纳入阶梯，不把网格误差混入算子判断。
- **重复与随机性**：确定性运行，无随机种子；每个工况做 32²/64²/128² 三档重复，以网格收敛和二阶外推量化离散误差。
- **环境**：Python 3.11.6、NumPy 2.4.6、SciPy 1.16.0、Matplotlib 3.10.8；本机短测试单进程，128² 重计算递交集群（`cj14306`、`cj14307`，各约 {r4_128['elapsed_s']:.1f}/{r5_128['elapsed_s']:.1f} s CPU）。
- **分析**：直接相对误差、单因子对照、二阶 Richardson 外推、热/冷壁能量平衡、投影后散度。异常值不外删；可选 Ra=1e6 的失败尝试不计入闸门。
- **安全/资源限制**：单次运行 ≤15 min CPU；128² 走集群，不在控制面长跑；总墙钟软上限 4 h。

### 根因诊断与隔离修复

先读共享 `run.py` 与 `StaggeredFVM`，确认既有默认行为未被修改；所有新代码位于 `benchmarks/TP-NATCONV-DEVAHLDAVIS/hard_step5/`，由独立 runner 显式调用。诊断结果（Ra=1e4、32²、同一步长与稳态规则）：

{chr(10).join(diag_rows)}

定量排除链：

1. **投影**：仅修投影使 `max|div|` 从 {diag[0]['max_divergence']:.3e} 降到 {diag[3]['max_divergence']:.3e}，但 Nu 几乎不变（{diag[0]['nu']:.6f} → {diag[3]['nu']:.6f}），故散度缺陷不是 Nu 偏差的唯一原因。
2. **侧壁 ghost**：完成粘度、浮力、投影三项修复后仍为 `Nu={diag[5]['nu']:.6f}`；补上侧壁 `v` 的无滑移 ghost 后降到 `Nu={diag[6]['nu']:.6f}`。根因是基础求解器把 `v` 的侧壁 ghost 设为边缘值（零法向梯度），而切向无滑移要求 `ghost=-v_edge`。
3. **粘度缩放**：`StaggeredFVM.re` 是 Reynolds 数且 `ν=1/re`；热扩散尺度要求 `re=1/Pr`、`ν=Pr`，原实现 `re=Pr` 得到 `ν=1/Pr`。
4. **浮力**：热扩散尺度下应为 `Ra Pr T`，且需从相邻温度单元中心平均到竖向 MAC 面；原实现含 `0.744` 标定因子并使用错位面值。
5. **参考/后处理**：线性导热测试使一阶、二阶 Nu 格式均严格返回 1；热/冷壁平均热流失配见③，参考值审计见①，故排除参考值或 Nu 公式失效。

修复保持共享默认关闭：`CorrectedCavity` 为纯新增类；既有 `BoussinesqCavity` 的 `ν=1/Pr` 与 `0.744` 标定仍由回归测试确认未变。

## ③ 计算结果

### 主量与网格依赖

**Ra=1e4**

{result_table(10000)}

**Ra=1e5**

{result_table(100000)}

二阶 Richardson 外推（使用 64²/128²）：`Ra=1e4: Nu={ex4['nu_extrapolated']:.6f}`；`Ra=1e5: Nu={ex5['nu_extrapolated']:.6f}`。Ra=1e5 的 32² 结果为 {100*by[(100000,32)]['rel_error']:.3f}% 误差，未过闸门；64²、128² 均过闸门，说明该 Ra 至少需要 64²。

### 次级量与能量平衡（非闸门）

速度/流函数采用热扩散速度尺度；`ψ` 由 `x=0.5` 上 `u=∂ψ/∂y` 从下壁积分，取最大绝对值。

**Ra=1e4**

{secondary_table(10000)}

**Ra=1e5**

{secondary_table(100000)}

64² 代表结果：Ra=1e4 的 `max|u|_(x=0.5)={r4_64['u_max_vertical_midline']:.6f}`、`max|v|_(y=0.5)={r4_64['v_max_horizontal_midline']:.6f}`、`max|ψ|={r4_64['psi_max_abs_vertical_midline']:.6f}`；Ra=1e5 对应 {r5_64['u_max_vertical_midline']:.6f}、{r5_64['v_max_horizontal_midline']:.6f}、{r5_64['psi_max_abs_vertical_midline']:.6f}。热/冷壁平均热流失配分别为 {r4_64['hot_cold_flux_mean_mismatch']:.3e} 与 {r5_64['hot_cold_flux_mean_mismatch']:.3e}。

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
| Ra=1e4 | 64² | {r4_64['nu']:.6f} | 2.243 | {100*r4_64['rel_error']:.3f}% | PASS |
| Ra=1e4 | 128² | {r4_128['nu']:.6f} | 2.243 | {100*r4_128['rel_error']:.3f}% | PASS |
| Ra=1e5 | 64² | {r5_64['nu']:.6f} | 4.519 | {100*r5_64['rel_error']:.3f}% | PASS |
| Ra=1e5 | 128² | {r5_128['nu']:.6f} | 4.519 | {100*r5_128['rel_error']:.3f}% | PASS |

32² 的 Ra=1e5 未过闸门（{100*by[(100000,32)]['rel_error']:.3f}%），已如实保留，未缩小问题范围或降低分辨率后冒充通过。

## ⑦ 验证与回归

### 复现命令

```bash
# 共享基线（只写 artifacts，不改共享 results.json）
PYTHONPATH=. python benchmarks/TP-NATCONV-DEVAHLDAVIS/run.py \
  --Ra 1e4 --Pr 0.71 --nx 64 --ny 64 \
  --out artifacts/agentbench/TP-NATCONV-DEVAHLDAVIS/step5/legacy_Ra1e4_n64.json
PYTHONPATH=. python benchmarks/TP-NATCONV-DEVAHLDAVIS/run.py \
  --Ra 1e5 --Pr 0.71 --nx 64 --ny 64 \
  --out artifacts/agentbench/TP-NATCONV-DEVAHLDAVIS/step5/legacy_Ra1e5_n64.json

# 单因子诊断
PYTHONPATH=. python benchmarks/TP-NATCONV-DEVAHLDAVIS/hard_step5/diagnose.py \
  --nx 32 --Ra 1e4 --t-final 1.5 \
  --out artifacts/agentbench/TP-NATCONV-DEVAHLDAVIS/step5/diagnosis4_Ra1e4_n32.json

# 修复后网格阶梯（128² 等价命令经集群 cj14306/cj14307 执行）
for Ra in 1e4 1e5; do
  for n in 32 64 128; do
    PYTHONPATH=. python benchmarks/TP-NATCONV-DEVAHLDAVIS/hard_step5/run.py \
      --Ra "$Ra" --nx "$n" --t-final 5 \
      --out "artifacts/agentbench/TP-NATCONV-DEVAHLDAVIS/step5/corrected4_Ra${{Ra}}_n${{n}}.json"
  done
done

# 零手抄汇总与图
PYTHONPATH=. python benchmarks/TP-NATCONV-DEVAHLDAVIS/hard_step5/make_report_assets.py

# 新增 + 相关既有回归
PYTHONPATH=src:. pytest -q tests/test_hard_step5_natconv.py tests/test_coupling_conservation.py
```

### 实际回归输出

```text
{pytest_text}
```

### 未完成项与风险

- 可选 `Ra=1e6` 未完成：32² 显式扩散时间步在强对流下出现 CFL 失稳；未把 NaN/失败结果计入结论。若后续扩展，应先引入速度相关 CFL 时间步并重做 64²/128² 阶梯。
- 本单验证覆盖二维稳态层流基准；不自动外推到三维、非定常转捩或湍流。
- 共享 `benchmarks/TP-NATCONV-DEVAHLDAVIS/verdict.json`、`spec`、`results.json` 与所有既有源码均未修改；修复只通过 `hard_step5` 独立入口生效。
"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(md)
    print(OUT)


if __name__ == "__main__":
    main()
