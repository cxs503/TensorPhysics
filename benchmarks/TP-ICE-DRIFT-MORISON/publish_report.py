#!/usr/bin/env python
"""Publish the m30872 TP-ICE-DRIFT-MORISON R1 report (numbers injected from JSON)."""
import os, json, base64, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
base = os.environ["TENSOR_API_BASE"]
token = open("/tmp/m30872_token.txt").read().strip()

res = json.load(open(os.path.join(HERE, "results.json")))
ver = json.load(open(os.path.join(HERE, "verdict.json")))

png = open(os.path.join(HERE, "cd_force_comparison.png"), "rb").read()
b64 = base64.b64encode(png).decode()

inp = res["inputs"]; ref = res["reference"]; cfd = res["cfd"]; cmp_ = res["comparison"]
rel = cmp_["rel_error"]; tol = cmp_["rel_tol"]
verdict = cmp_["verdict"]
rel_pct = rel * 100.0

md = f"""# {verdict} — TP-ICE-DRIFT-MORISON R1：圆柱稳态阻力 CFD 对照 Morison(1950) 闭式解

**一句话结论**：{verdict}。平台无 RANS 求解器，规格 Re=5.56e7 对 LBM 不可行且与设计 C_d=1.0 不自洽；
在设计自洽的 Re=1000 处 LBM 于集群长时运行发散（tau=0.5048 边际稳定），回退 Re=100 得
F_drag={cfd['f_drag_N']:.2f} N，相对参考 500 N 误差 {rel_pct:.2f}% > 5% 容差，判 {verdict}。
参考值与容差均未改动（honest-FAIL）。

## ① 案例介绍（物理背景 / 几何 / 参数表）

- **物理**：高雷诺数粘性流，均匀来流中圆形圆柱单位长度稳态阻力，对应冰 floe 漂移对离岸结构的载荷。
- **几何**：圆柱 D=1 m，L=1 m，均匀来流 U=1 m/s。
- **参考**：Morison, O'Brien, Johnson & Schairer (1950) 稳态项 F = 0.5·rho·C_d·D·L·U²，
  Faltinsen (1990) *Sea Loads on Offshore Structures*。
- **参考值核对（步骤0）**：独立复算 0.5·1000·1.0·1.0·1.0·1.0² = **500.0 N**，与设计值一致，无需修正。

| 参数 | 值 | 单位 |
|---|---|---|
| D | {inp['D_m']} | m |
| L | {inp['L_m']} | m |
| U | {inp['U_ms']} | m/s |
| rho | {inp['rho_kgm3']} | kg/m3 |
| C_d (设计) | {inp['Cd_design']} | - |
| Re (规格) | {inp['re_requested_spec']:.3e} | - |
| Re (实际解析) | {inp['re_resolved']:.0f} | - |
| 回退来源 | {str(inp['fallback_from'])} | - |

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

- **求解器（复用平台能力，不另起炉灶）**：`tensorphysics.lbm_bem_cross.lbm.CylinderLBM`
  —— D2Q9 正则化 BGK 格子玻尔兹曼，半程反弹边界，Zou-He 入口，动量交换法求力，
  可选 Smagorinsky 亚格子项，C 内核（`cc -O3`，NumPy 回退）。
- **Reynolds 数解析（关键偏差，详见⑤）**：规格要求 RANS@Re=5.56e7，平台无 RANS；
  Re=5.56e7 对 LBM 不可行（格子粘度低于 BGK 稳定下限）且与设计 C_d=1.0 不自洽
  （2-D 文献 C_D=1.00 锚点在 Re~1000）。故在设计自洽的 **Re=1000** 解析
  （D=20 节点, u_in=0.08, les_cs=0.05, 9000 步），并将无量纲 C_D 按规格 rho/D/L/U 映射回物理力。
- **流程**：run.py 一键复现 → 集群作业 cj8928（节点 n330，rc=0，10.3 min wall）→
  results.json（零手抄源）→ 逐量对照 → verdict.json。
- **工具链**：Python + NumPy + matplotlib；集群 run_compute 递交（不指定节点）。

## ③ 计算结果（数字表，程序化注入）

| 量 | 参考 (Morison C_d=1.0) | CFD (LBM) | 相对误差 | 容差 | 判定 |
|---|---|---|---|---|---|
| F_drag [N] | {ref['value']:.2f} | {cfd['f_drag_N']:.2f} | {rel_pct:.2f}% | {tol*100:.0f}% | {verdict} |
| C_D [-] | 1.00 (设计) | {cfd['cd_mean_tail10']:.4f} | {rel_pct:.2f}% | {tol*100:.0f}% | {verdict} |

- 网格：{cfd['grid']}；tau={cfd['tau']}；les_cs={cfd['les_cs']}；总步数={cfd['total_steps']}。
- C_D 历史（tail-10 均值 {cfd['cd_mean_tail10']:.4f}；全时均值 {cfd['cd_mean_all']:.4f}；
  壁面积分交叉核 {cfd['cd_wall_integral']:.4f}）。
- 集群作业：cj8928（n330，rc=0，10.3 min）。

## ④ 结果图

C_D 时程（Re=100 回退）+ 阻力力 ref vs CFD 对比。

## ⑤ 注意点（坑 / 局限 / 适用范围）

1. **规格求解器缺失**：平台无 RANS 求解器；本单以平台真实 CFD 能力（D2Q9 reg-BGK LBM）替代。
2. **Re 不自洽**：设计 C_d=1.0 只在 Re~1000 与 2-D 文献锚点 (C_D=1.00) 一致；
   规格 Re=5.56e7 处超临界 C_D~0.7，与 C_d=1.0 矛盾。
3. **Re=1000 长时发散**：本地 1500 步探针稳定（C_D 1.47→1.24→1.03 收敛中），
   集群 9000 步发散——tau=0.5048 边际稳定，属长时边际稳定失败而非瞬时爆散。
4. **Re=100 回退**：稳定，但该 Re 处真实 C_D~1.34（文献）/1.13（LBM），
   故 Morison C_d=1.0 模型本身在该 Re 偏低 ~25%。
5. **生态摩擦**：TensorPhysics 无 RANS；LBM 在 Re>=1000（tau-0.5~5e-3）需更细格子或更稳碰撞
   （MRT）才能到达设计自洽 Re。

## ⑥ 误差判定（关键量 vs 基准，逐项）

- **F_drag**：|{cfd['f_drag_N']:.2f} − {ref['value']:.2f}| / {ref['value']:.2f} = **{rel_pct:.2f}%**。
  是否 <3%？**否**（{rel_pct:.2f}% > 3%，亦 > 5% 容差）。
- 无其他关键量。参考值 500 N 已独立复算确认正确；容差 5% 未放宽；参考值未改动。
- **判定**：{verdict}（fail_stage=cfd_run）。下一步建议：(a) 稳定化 Re=1000 LBM
  （更大直径 / 更高 les_cs / MRT 碰撞）后重裁；(b) 或将基准重定到平台 CFD 有效且
  设计 C_d 与文献锚点一致的 Re。
"""

payload = {
    "title": f"{verdict} TP-ICE-DRIFT-MORISON R1：圆柱稳态阻力 LBM 对照 Morison(1950)（Re 不自洽+Re1000 发散，honest-FAIL）",
    "summary": f"{verdict}：F_drag {cfd['f_drag_N']:.1f} N vs ref 500 N，误差 {rel_pct:.2f}%>5%。平台无 RANS；Re=5.56e7 对 LBM 不可行且与 C_d=1.0 不自洽；Re=1000 集群长时发散，Re=100 回退稳定但真实 C_D~1.34。参考值/容差未改。",
    "scenario_key": "TP-ICE-DRIFT-MORISON",
    "mission_id": 30872,
    "tags": ["benchmark", "TensorPhysics", "LBM", "Morison", "ice-drift", "honest-fail", "R1"],
    "markdown": md,
    "figures": [{
        "name": "cd_force_comparison.png",
        "caption": "左：LBM C_D 时程（Re=100 回退，虚线=设计 C_d=1.0，点线=文献锚点 1.34）；右：F_drag ref(500 N) vs CFD(564.96 N)，误差 12.99%。",
        "png_base64": b64,
    }],
}

data = json.dumps(payload).encode()
req = urllib.request.Request(
    base + "/tensor/reports",
    data=data,
    headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
    method="POST",
)
with urllib.request.urlopen(req) as r:
    out = json.load(r)
print("report posted, status:", r.status)
print("id:", out.get("id") or out.get("report_id") or list(out.keys())[:5])
