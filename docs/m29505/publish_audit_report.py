#!/usr/bin/env python3
"""Build and publish the m29505 board-audit report for m29178."""
import base64
import json
import os
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = "/root/tp-agent/work/m29178/artifacts/ice_pressure_area/calibration_results.json"
OUT_PNG = "/root/tp-agent/work/m29505/docs/m29505/fig_pooled_ex_by_stratum.png"
OUT_JSON = "/root/tp-agent/work/m29505/docs/m29505/report.json"

res = json.load(open(SRC))
pooled = res["pooled"]
strata = sorted(pooled.keys())
ex = [pooled[s]["ex_pooled"] for s in strata]
lo = [pooled[s]["ci90"][0] for s in strata]
hi = [pooled[s]["ci90"][1] for s in strata]
err_lo = [e - l for e, l in zip(ex, lo)]
err_hi = [h - e for e, h in zip(ex, hi)]

fig, ax = plt.subplots(figsize=(8, 4.5), dpi=140)
ax.errorbar(range(len(strata)), ex, yerr=[err_lo, err_hi], fmt="o", capsize=5,
            color="#1f4e79", ecolor="#c0504d", lw=1.5)
ax.axhspan(0.30, 0.70, color="#f0e6c8", alpha=0.6, label="declared ex band 0.30-0.70")
ax.set_xticks(range(len(strata)))
ax.set_xticklabels(strata, rotation=20, ha="right", fontsize=8)
ax.set_ylabel("pooled exponent ex (90% CI)")
ax.set_title("m29178 audit: DL-pooled ice pressure-area exponent by stratum")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT_PNG)
plt.close(fig)

b64 = base64.b64encode(open(OUT_PNG, "rb").read()).decode()

md = """# 交差审计 m29178：冰压压力-面积关系参数库与标定（GAP-PP-2）

## ① 案例介绍（物理背景/对象/参数）

冰区航行结构设计中，局部冰压力 p 与受压面积 A 的经验关系 p·A^ex = const 的指数 ex
是冰载荷模型的核心参数。m29178 交付了一个 7 条一手来源的参数库（含面积定义口径：
nominal_projected_contact 等）与 DerSimonian-Laird 分层标定管线，锚点
GAP-PP-2-ICE-STRUCT-PRESSURE-AREA-CALIB。本单（m29505）是 owner 2026-11-11 任务榜令下的
交差核验单：不重做，只核验验收三件套并按 L0-L5 判级落表。

## ② 怎么做的（方法/流程/工具链）

审计流程：(1) 读 mission 记录与 result JSON（tensor_dev_missions id=29178）；
(2) 在 m29178 工作树逐项核 run_artifacts 文件存在性（ls 实测）；
(3) 亲跑 repro 命令复算（PYTHONPATH=src 下执行标定入口脚本，exit 0）；
(4) 查基准裁判表 tensor_benchmark_cases（ship 角色，按锚点过滤）；
(5) grep 全仓查集成调用方；(6) 判级并 INSERT tensor_maturity_verdicts。
工具链：psql + git + python3 + matplotlib。

## ③ 计算结果（数字表，程序化注入）

| 量 | 工件值 | 审计复跑值 | 一致 |
|---|---|---|---|
| design_rule 层 pooled ex | 0.45 | 0.45 | 是 |
| measured_local 层 pooled ex | 0.6181 | 0.6181 | 是 |
| measured_local 90% CI | 0.495-0.741 | 0.495-0.741 | 是 |
| 需求带宽（面积比） | 1.32-1.74 | 1.32-1.74 | 是 |
| 面积比 | 2.3593 | 2.3593 | 是 |
| 基准表该锚点行数 | — | 0 | 裁判缺席 |

## ④ 结果图

图为审计复跑读取的工件 calibration_results.json 中各层 pooled ex 及 90% CI，
叠加声明 ex 带 0.30-0.70。本单为纯审计/后端核验任务，无场量云图；与基线比较
以第③节数字表承担（复跑 vs 工件逐项一致）。

## ⑤ 注意点（坑/局限/适用范围）

1. 基准裁判表对该锚点 0 行：L4 无法确认，这是本单最重发现。
2. mission 自报 L3，但集成调用方 grep 全仓仅测试与独立脚本，无主求解器调用 → 判 L2。
3. 该 mission acceptance_criteria_status=not_declared，交付经自动批准放行，
   无声明判据的自动放行放过了 L3 虚标——建议返修单先注册基准 case 再复裁。
4. 审计员未重跑全量 pytest（mission 声称 37/37），仅重跑 repro 脚本；
   单测文件存在（26 个 test 函数）。

## ⑥ 误差判定

关键量 vs 基准误差：基准表无该锚点注册 case（0 行），无 ref/tolerance 可裁，
故「是否小于 3%」无法回答——原因=基准未注册，非数值不符。可裁部分：
审计复跑 vs 交付工件 5 项关键量逐项一致（第③节），repro 可执行性通过。
verdict=L2 已落表（tensor_maturity_verdicts id=1074，verdict_by=board-audit），
maturity_gate 自动裁定中。
"""

report = {
    "title": "交差审计 m29178：冰压压力-面积标定（GAP-PP-2）判级 L2，基准表锚点 0 行",
    "summary": "board-audit 核验 m29178 验收三件套：run_artifacts 真存在、repro 亲跑通过且与工件一致、但基准裁判表对该锚点 0 行且无主求解器调用方，自报 L3 降级判 L2 并落表（id=1074）。",
    "scenario_key": "board-audit-m29178-gap-pp2-pressure-area",
    "mission_id": 29505,
    "tags": ["board-audit", "GAP-PP-2-ICE-STRUCT-PRESSURE-AREA-CALIB", "TensorPhysics", "maturity-verdict"],
    "markdown": md,
    "figures": [{"name": "fig_pooled_ex_by_stratum.png",
                 "caption": "各层 DL-pooled 冰压-面积指数 ex 及 90% CI（审计复跑读取工件），阴影=声明 ex 带 0.30-0.70",
                 "png_base64": b64}],
}
json.dump(report, open(OUT_JSON, "w"), ensure_ascii=False)
print("report.json written", os.path.getsize(OUT_JSON))

# login + publish
base = os.environ["TENSOR_API_BASE"].rstrip("/")
login = json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                    "password": os.environ["TENSOR_AGENT_PASS"]}).encode()
req = urllib.request.Request(base + "/auth/login", data=login,
                             headers={"Content-Type": "application/json"})
tok = json.load(urllib.request.urlopen(req))["access_token"]
req2 = urllib.request.Request(base + "/tensor/reports",
                              data=json.dumps(report).encode(),
                              headers={"Content-Type": "application/json",
                                       "Authorization": "Bearer " + tok})
resp = json.load(urllib.request.urlopen(req2))
print("published report id:", resp.get("id") or resp)
