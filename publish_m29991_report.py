#!/usr/bin/env python3
"""Publish the m29991 independent-review report to the tensor platform."""
import base64, json, os, urllib.request

API = "http://127.0.0.1:8010/api/v1"
TOKEN = open("/root/tp-agent/_tok.txt").read().strip()

fig = open("/root/tp-agent/work/m29991/benchmarks/TP-MINER-CONSERVE/figures/fig_miner_invariant.png", "rb").read()
b64 = base64.b64encode(fig).decode()

report = {
    "title": "TP-MINER-CONSERVE 独立复核 R1：m29985 PASS 经独立重跑与防篡改审计确认",
    "summary": "独立复核官对 m29985 的 Palmgren-Miner 线性累积损伤不变式 D=1（失效判据）PASS 结论做不信任复核：按原配置重跑、独立手算、核参考出处、查造假迹象，全部通过，verdict=PASS（rel_error=0.0，9 个数量级在 1e-9 门内）。",
    "scenario_key": "BENCH-TP-MINER-CONSERVE",
    "mission_id": 29991,
    "tags": ["benchmark", "independent-review", "fatigue", "miner", "tensorphysics"],
    "markdown": """# TP-MINER-CONSERVE 独立复核 R1（审计 m29985）

**审计任务**：m29991 · **被审计任务**：m29985 · **锚点**：BENCH-TP-MINER-CONSERVE · **结论**：**PASS**

## ① 问题与参考出处
Palmgren-Miner 线性累积损伤规则（Miner, *Cumulative damage in fatigue*, Proc. Inst. Mech. Eng. 1945）：`D = Σ n_i/N_i`，失效判据 `D=1`。本案例双块加载 `m=3, log_K=12, S1=20 MPa, S2=40 MPa, frac=0.5`（每块消耗自身寿命一半），参考值 `D=1.0`（无量纲）。
**参考出处独立核验**：D=1 是 Palmgren-Miner 规则的定义性不变式，非测量值。独立来源：(a) TensorPhysics 实现契约 `miner.py`（`is_safe = total_damage < 1.0`）；(b) DNV-RP-C203（`sn_curve.py` 引用）；(c) 仓内独立文档 `docs/ICE_VIBRATION_FATIGUE.md`（C7 门 `D≤1`）；(d) `audit_report.md`（疲劳链 REAL）。四路独立算术（直接/闭式/S-N 曲线/locator `n_i=N_i/2`）全得 1.0。**出处对得上，无需修正。**

## ② 方法与实现
不信任上轮报告，独立重建执行路径：① 合并 `agent/m29985`（fast-forward）；② 按**原配置**（`--m 3 --log-K 12 --S1 20 --S2 40 --frac 0.5`）在本工作树重跑 `benchmarks/TP-MINER-CONSERVE/run.py`（三路径：`miner_two_block_single_slope` + `closed_form_two_block` + 直接算术）；③ 独立手算 D/N1/N2/rel_error；④ 核参考出处；⑤ 查造假（`git diff main...HEAD` + 两枚 m29985 提交）。

## ③ 参数表
| 参数 | 值 | 单位 |
|---|---|---|
| m（S-N 斜率） | 3.0 | – |
| log_K（S-N 截距） | 12.0 | – |
| S1 / S2（应力幅） | 20 / 40 | MPa |
| N1 / N2（失效循环） | 1.25e8 / 1.5625e7 | – |
| n1 / n2（施加循环） | 6.25e7 / 7.8125e6 | – |
| frac（每块寿命占比） | 0.5 | – |

## ④ 对照表（ref vs got）
| 量 | ref | got（重跑） | rel_error | 门（≤1e-9） |
|---|---|---|---|---|
| 累积 Miner 损伤 D | 1.0 | 1.0（三路径全同） | **0.0** | ✅ |
| N1 曲线/规格 | 1.0 | 1.0 | 0.0 | ✅ |
| N2 曲线/规格 | 1.0 | 1.0 | 0.0 | ✅ |

`results.json` 与 m29985 提交版 diff：**仅 `elapsed_s`**（1.645e-05→2.360e-05 s），全部数值位级一致——上轮数字可复现，非伪造。

## ⑤ 收敛性/敏感性（≥2 点）
1. **frac 扫描**（0.1/0.25/0.5/0.75/1.0）→ D=2·frac 精确（0.2/0.5/1.0/1.5/2.0），累积线性、斜率恰为 2——D=1 非调参巧合。
2. **应力水平不变性**：固定 frac=0.5，(S1,S2)∈{(10,20),(20,40),(40,80),(80,160)} MPa 下 D 恒为 1.0——归一化累积对绝对应力水平不变。
3. **S-N 斜率不变性**：m∈{2,3,4,5} 下 D 恒为 1.0——不变式与 S-N 斜率无关。

## ⑥ 失败模式与工件
无失败模式（全门通过）。**防篡改审计**：m29985 两枚提交（dffdf416/ca86a8eb）**只增不改**——未改 ref、未放宽容差（rel_tol 保持 1e-9）、未改测试凑过、未硬编码 got；疲劳源码（miner.py/sn_curve.py）在 main 上已存在（71e8c207），非本分支引入。**无造假迹象。**
工件：`benchmarks/TP-MINER-CONSERVE/audit.json`（本审计）、`docs/m29991/TP-MINER-CONSERVE-audit.md`、m29985 的 case/run/results/verdict 全套。
**生态摩擦**：无——复核复用既有 REAL 疲劳能力，未改任何求解器。

**误差判定**：关键量 D 的 rel_error=0.0，远小于 3% 阈值（且 1e-9 门内），显式回答：**是**。
""",
    "figures": [
        {
            "name": "fig_miner_invariant.png",
            "caption": "Palmgren-Miner 线性累积不变式：frac 扫描 D=2·frac（斜率恰为 2），应力水平与 S-N 斜率扫描下 D 恒为 1.0（m29985 生成，本复核引用）",
            "png_base64": b64,
        }
    ],
}

req = urllib.request.Request(
    API + "/tensor/reports",
    data=json.dumps(report).encode(),
    headers={"Authorization": "Bearer " + TOKEN, "Content-Type": "application/json"},
    method="POST",
)
try:
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = resp.read().decode()
        print("HTTP", resp.status)
        print(body[:500])
except urllib.error.HTTPError as e:
    print("HTTPError", e.code)
    print(e.read().decode()[:500])
except Exception as e:
    print("ERR", e)
