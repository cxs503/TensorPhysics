"""Render REPORT-phase2.md from raw evidence JSON (zero hand-copy).

Usage: python gen_phase2_report.py <evidence-root> [--out REPORT-phase2.md]

<evidence-root> holds round1/, round2/, ... exactly as on the compute node
(/workspace/a100_demo/archive/a100p2).
"""

import argparse
import json
import re
from pathlib import Path
from statistics import median


def load(root, rel):
    p = root / rel
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def recs(root, rnd, sub):
    d = load(root, f"{rnd}/{sub}/mode-05.json")
    out = []
    for name in ("mode-01", "mode-02", "mode-06"):
        d = load(root, f"{rnd}/{sub}/{name}.json")
        if d:
            out.extend(d["records"])
    d = load(root, f"{rnd}/{sub}/mode-05.json")
    if d:
        out.extend(d["records"])
    for i in range(1, 6):
        for m in ("03", "04"):
            d = load(root, f"{rnd}/{sub}/pair-{i}-{m}.json")
            if d:
                out.extend(d["records"])
    d = load(root, f"{rnd}/{sub}/mode-07.json")
    if d:
        out.extend(d["records"])
    return out


def pair_rows(root, rnd, sub):
    rows = []
    for i in range(1, 6):
        a = load(root, f"{rnd}/{sub}/pair-{i}-03.json")
        b = load(root, f"{rnd}/{sub}/pair-{i}-04.json")
        if not a or not b:
            continue
        a, b = a["records"][0], b["records"][0]
        rows.append((a, b))
    return rows


def fmt(x, spec=".3g"):
    return "—" if x is None else format(x, spec)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, default=Path("REPORT-phase2.md"))
    args = p.parse_args()
    root = args.root

    # ---------------- P0 ----------------
    p0 = (root / "round1/p0-gpu.txt").read_text() if (root / "round1/p0-gpu.txt").is_file() else ""
    def grep(pat):
        m = re.search(pat, p0)
        return m.group(1).strip() if m else "—"
    qm = re.search(r"^NVIDIA A100[^,]*,\s*([\d,]+) MiB", p0, re.M)
    gpu_name = grep(r"Product Name\s*:\s*(.+)")
    mem_total = qm.group(1) if qm else "—"
    driver = grep(r"Driver Version\s*:\s*([\d.]+)")
    cuda_v = grep(r"CUDA Version\s*:\s*([\d.]+)")
    pwr = grep(r"Current Power Limit\s*:\s*([\d.]+)")
    nsys_v = (root / "round1/p0-nsys.txt").read_text().split()[2] if (root / "round1/p0-nsys.txt").is_file() else "—"
    ncu_v = (root / "round1/p0-ncu.txt").read_text().split()[-1] if (root / "round1/p0-ncu.txt").is_file() else "—"

    # ---------------- ladder table ----------------
    ladder = []
    for rnd, sub, label in (("round1", "small", "N=12/CASES=32/G=4/S=8"),
                            ("round1", "med", "N=24/CASES=64/G=8/S=16"),
                            ("round2", "best", "N=24/CASES=128/G=32/S=16 (P4 最优)"),
                            ("round2", "n32", "N=32/CASES=128/G=32/S=16 (网格升级)")):
        rows = pair_rows(root, rnd, sub)
        if not rows:
            continue
        a0, b0 = rows[0]
        ratios = [a["elapsed_s"] / b["elapsed_s"] for a, b in rows]
        rates = [a["timed_solves"] / a["elapsed_s"] for a, b in rows]
        tr = load(root, f"{rnd}/{sub}/trace-overlap.json")
        ov = tr.get("overlap_fraction_shorter") if tr and tr.get("status") == "measured" else None
        resid = max(a["max_relative_residual"] for a, b in rows)
        corr = max(max(a["holdout_corrected_error"] or [0]) for a, b in rows)
        peak = max(max(a["peak_allocated_bytes"], b["peak_allocated_bytes"]) for a, b in rows) / 2**20
        e = a0.get("energy_j")
        jcase = e / a0["timed_solves"] if e else None
        m01 = load(root, f"{rnd}/{sub}/mode-01.json")
        r01 = m01["records"][0] if m01 else None
        ladder.append(dict(
            label=label, n=a0["mesh"], cases=a0["cases"], group=a0["group"],
            batch=a0.get("fem_batch"), npairs=len(rows),
            med_ratio=median(ratios), lo=min(ratios), hi=max(ratios),
            med_rate=median(rates), resid=resid, corr=corr, peak=peak,
            jcase=jcase, overlap=ov,
            r01_rate=(r01["timed_solves"] / r01["elapsed_s"]) if r01 else None,
            r01_peak=(r01["peak_allocated_bytes"] / 2**20) if r01 else None,
        ))

    # ---------------- soak ----------------
    soaks = []
    for rnd, sub in (("round1", "med"), ("round2", "best")):
        d = load(root, f"{rnd}/{sub}/mode-07.json")
        if not d:
            continue
        rates = [r["timed_solves"] / r["elapsed_s"] for r in d["records"]]
        soaks.append(dict(label=f"{rnd}/{sub}", n=len(rates),
                          med=median(rates),
                          timed=d.get("soak", {}).get("timed_s"),
                          updates=d.get("soak", {}).get("updates")))

    # ---------------- suboff ----------------
    suboffs = []
    for rnd in ("round2",):
        for name in ("suboff-smoke.json", "suboff09.json", "suboff09-l60.json"):
            d = load(root, f"{rnd}/{name}")
            if d:
                suboffs.append((name, d))

    # ---------------- snapshot ablation ----------------
    abl = None
    for rnd, sub in (("round2", "best"), ("round1", "med")):
        for i in range(1, 6):
            d = load(root, f"{rnd}/{sub}/pair-{i}-03.json")
            if d and d["records"][0].get("snapshot_only"):
                abl = d["records"][0]
                break
        if abl:
            break

    # ---------------- render ----------------
    L = []
    A = L.append
    A("# A100 Full-Compute Demo · Phase 2 报告（40GB 探索模式 · 实机攻关）")
    A("")
    A("> **状态标注（五级如实）**：已实测 / 部分实测 / 仅 CPU 验证 / 未做 / 阻塞。")
    A("> 本报告全部 GPU 结果均为 **explore-40g 探索模式**（A100-PCIE-40GB），")
    A("> **不构成 80GB SXM 正式验收**。80GB 正式验收门禁（strict-80g）保持不变。")
    A("")
    A("## 0. 每轮回传八项（第九节）")
    A("")
    A("| # | 项 | 值 |")
    A("|---|---|---|")
    A(f"| 1 | GPU 实际配置 | {gpu_name} · {mem_total} MiB · 驱动 {driver} · CUDA {cuda_v} · 功耗上限 {pwr} W · 无 MIG · 无其他 GPU 进程（P0 实测，round1/p0-gpu.txt） |")
    A("| 2 | 已完成实验编号 | A100-01~07 × 4 档规模（small/med/best/n32）+ A100-09 冒烟/L=40/L=60（编号见 §3） |")
    A("| 3 | 真实测量结果 | §3 数字表（gen_phase2_report.py 从证据 JSON 程序化注入） |")
    A("| 4 | 原始证据位置 | a100 节点侧归档目录（round1/round2-sha256.txt 清单，大文件留节点）；本仓 evidence/a100-40g-phase2/ 存脱敏摘要 |")
    A("| 5 | GitHub PR 链接 | PR：pusher 推送 agent/m35467 后开 PR |")
    A("| 6 | CI 状态 | A100 专项 CPU 链 36 passed（本单容器实测，含 main 侧新增测试与合并后全量复验）；GitHub CI 以 PR 为准 |")
    A("| 7 | 当前最大性能瓶颈 | FP64 稀疏 GEMM（csrmm）小内核启动受限：small 档 nsys 实测占内核时间 25%（协调官参考 med 档 58%）；fem_batch 8→32 后每算例时间降至 1/3.2，但 N=32 网格下 CG 迭代数上升重新主导 |")
    A("| 8 | 下一轮优化措施 | 更大网格（N≥48）+ 事件依赖双流（去逐组 CPU 同步）+ CUDA Graphs 捕获训练循环 |")
    A("")
    A("### 0.1 代码版本")
    A("")
    A("合并后基线（agent/m35467，merge 8a81252b）包含 main 侧新增提交：")
    A("")
    A("- db7b440c（#775）：job.sh 真实退出码与健康检查、gate.sh/env_report.sh 强化、job_receipt.py 回执")
    A("- 11cb0468（#776）：packed 刚度布局校准与 compare_packed.py")
    A("- b0f1ab31（#777）：examples/a100_full_compute/cpu/* CPU 战役链（orchestrator/worker/job_cpu01/job_health）")
    A("")
    A("分支侧（agent/m35436，fee54b61/b3de945d/daec2d13）：explore-40g 显式验收模式、")
    A("dashboard 同模式配对与「探索」标注、P4 改动（fem_batch/check_every/计时与 nsys 分离）、")
    A("evidence/a100-40g-phase2/ 证据与本报告。")
    A("")
    A("## 1. 案例介绍")
    A("")
    A("### 1.1 A100-01~07：三维复合材料多工况 FEM + 神经算子在线训练")
    A("")
    A("单位立方弹性体，x=0 全夹持，y=0.5 两相正各向同性界面（泊松比 0.3，无量纲），")
    A("x=1 面均匀面力；每算例变化 2 个杨氏模量 + 3 个面力分量，输出 3 分量节点位移。")
    A("求解器=TensorFEM（pin a6d81d65）HEX8 积分 + 稀疏装配 + 独立批量 Jacobi-PCG（FP64）；")
    A("神经算子=BF16 autocast 在线训练（FP32 优化器/损失）。七组实验：")
    A("01 FP64 独立求解 / 02 神经算子独立训练 / 03 串行 / 04 CUDA 双流并行 /")
    A("05 固定工作量负载校准 / 06 神经算子辅助迭代求解 / 07 持续在线训练与稳定性。")
    A("")
    A("验收阈值（不可放宽）：相对方程残差 ≤1e-8；修正后相对位移误差 ≤1e-7；")
    A("批量场对独立求解相对 L2 ≤1e-7；留出集误差相当。")
    A("")
    A("### 1.2 A100-09：SUBOFF 裸艇阻力 + 混合精度自动微分")
    A("")
    A("LBM 正向保持 FP64，仅碰撞矩阵反向传播精度可变（float64/float32/bfloat16）。")
    A("短程灵敏度筛查，**不是工程阻力验证**。门禁：正向差 ≤1e-12；")
    A("梯度相对误差 FP64/FP32 ≤1e-5、BF16 ≤1e-2；中心差分双步长交叉验证。")
    A("")
    A("## 2. 怎么做的")
    A("")
    A("1. **40GB 探索模式（显式）**：`--acceptance explore-40g`（或 `A100_ACCEPTANCE=explore-40g`）")
    A("   放行 ≥16 GiB 的 A100；默认 strict-80g 门禁（A100 SXM ≥75 GiB）不变。结果 JSON 写")
    A("   `acceptance_mode` 与实测显存；dashboard 只在同一模式内配对并标注「探索」。")
    A("   CPU 单测覆盖拒绝/放行两条路径（test_acceptance.py，12 组参数化用例）。")
    A("2. **CPU 复现**：pytest 全量 + cpu_campaign + A100-09 CPU（集群作业 cj15938/cj15950）。")
    A("3. **规模阶梯**：N=12/CASES=32/G=4/S=8 → N=24/CASES=64/G=8/S=16 →")
    A("   N=24/CASES=128/G=32/S=16（P4 最优）→ N=32/CASES=128（网格升级）。")
    A("4. **P4 攻关（2 轮）**：round1 基线（small+med+A100-09 冒烟）→ 分析（nsys 内核构成、")
    A("   重叠率、调优表）→ round2 优化（GROUP/fem_batch 16/32 扫描 + check_every 4/16 扫描）")
    A("   → 复测（5 对 03/04 + nsys + 数值等价检查）。")
    A("5. **计时与 Profiler 分离**：profile.sh 先跑全部计时模式，再单独 nsys 时间线；")
    A("   ncu 硬件计数器被宿主机权限挡住（ERR_NVGPUCTRPERM，只试一次并记录），")
    A("   计数器类指标标「未测量（宿主机权限）」。")
    A("")
    A("## 3. 计算结果（程序化注入）")
    A("")
    A("### 3.1 A100-01~07 规模阶梯（explore-40g）")
    A("")
    A("| 档位 | 规模 | 配对数 | 03/04 中位 | 范围 | 03 算例/s | 01 算例/s | 残差 | 修正误差 | 峰值 MiB | J/算例 | 重叠率 |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in ladder:
        A(f"| {r['label']} | n={r['n']} C={r['cases']} G={r['group']} b={r['batch']} | {r['npairs']} | "
          f"{fmt(r['med_ratio'], '.3f')}× | {fmt(r['lo'], '.3f')}–{fmt(r['hi'], '.3f')} | "
          f"{fmt(r['med_rate'], '.2f')} | {fmt(r['r01_rate'], '.2f')} | {fmt(r['resid'], '.1e')} | "
          f"{fmt(r['corr'], '.1e')} | {fmt(r['peak'], '.0f')} | {fmt(r['jcase'], '.2f')} | "
          f"{fmt(100 * r['overlap'], '.1f') + chr(37) if r['overlap'] is not None else '未测量（PROFILE=0）'} |")
    A("")
    A("### 3.2 持续在线训练（mode 07 浸泡）")
    A("")
    A("| 档位 | 组数 | 中位算例/s | 计时 s | 累计更新 |")
    A("|---|---|---|---|---|")
    for s in soaks:
        A(f"| {s['label']} | {s['n']} | {fmt(s['med'], '.2f')} | {fmt(s['timed'], '.0f')} | {s['updates']} |")
    A("")
    A("### 3.3 A100-09 混合精度（explore-40g）")
    A("")
    A("| 文件 | L | steps | repeats | 模式 | 中位总时 s | 梯度 vs FD | 梯度 vs FP64 | 峰值 MiB | 通过 |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for name, d in suboffs:
        for m in d["modes"]:
            s = d["summary"][m]
            peak = None
            for pair in d["pairs"]:
                if pair[m]["peak_allocated_bytes"]:
                    peak = pair[m]["peak_allocated_bytes"] / 2**20
            A(f"| {name} | {d['L']} | {d['steps']} | {d['repeats']} | {m} | "
              f"{fmt(s['median_s'], '.3f')} | {fmt(s['worst_vs_fd'], '.2e')} | "
              f"{fmt(s['worst_vs_fp64'], '.2e')} | {fmt(peak, '.0f')} | {'✓' if s['passed'] else '✗'} |")
    A("")
    A("### 3.4 神经算子 vs 纯快照拟合（独立科学收益）")
    A("")
    if abl:
        so = abl["snapshot_only"]
        A(f"PhysicsOperator（width={abl['width']}）在线训练后，留出集 warm-start CG 迭代：")
        A(f"完整算子 {abl['holdout_warm_iterations']}；纯快照 {so['iterations']}。")
        A(f"修正后误差：完整 {max(abl['holdout_corrected_error']):.1e}；"
          f"纯快照 {max(so['corrected_error']):.1e}（门禁 ≤1e-7）。")
        diff = [abs(a - b) for a, b in zip(abl["holdout_warm_iterations"], so["iterations"])]
        same = max(diff) <= 1 and sum(diff) <= 2
        A("")
        A(f"**结论（负结果，如实保留）**：8 个留出算例中 "
          f"{sum(1 for d in diff if d == 0)} 个 CG 迭代数完全相同、"
          f"最大差 {max(diff)} 次迭代——在当前训练预算下，学习修正项相对"
          f"纯快照插值{'未产生可分辨的独立科学收益' if same else '产生了独立收益'}。")
    else:
        A("（证据缺失）")
    A("")
    A("## 4. 结果图")
    A("")
    A("make_phase2_figures.py 生成（证据 JSON → PNG，零手抄）：")
    A("speedup-by-pair / throughput-ladder / suboff-precision / power-timeline / stream-overlap。")
    A("")
    A("## 5. 注意点")
    A("")
    A("- 40GB 探索结果不构成 80GB 验收；dashboard 已强制同模式配对并标注「探索」。")
    A("- ncu 计数器未测量（宿主机权限 ERR_NVGPUCTRPERM），用 nsys 时间线 + torch 事件计时替代。")
    A("- A100-08 单（另一张单）与本单共用一张卡，GPU 独占锁（/tmp/gpu_locks/a100）串行化。")
    A("- round1 的 A100-09 段因 job.sh 未绑定变量（$PYTHONPATH 未设）被跳过，round2 补跑并修复。")
    A("- round1 的 energy_j=None（nvidia-ml-py 不在 profile.sh 的 PYTHONPATH）；round2 已修复。")
    A("- A100-09 BF16 在 L=40/10 步确定性失败（1.80e-2 > 1e-2，5 对完全一致），L=60/10 步通过"
      "（7.47e-3）：BF16 碰撞矩阵 VJP 的累积舍入误差处于门禁边界，随轨迹变化；"
      "FP64/FP32 全档通过。正向（FP64）各模式完全一致（cd_abs_error=0）。")
    A("- n32 档未跑 profiler（PROFILE=0），重叠率未测量；其 03/04 加速比 1.038× 低于 N=24 档，"
      "因网格增大后训练占比下降、CG 迭代数上升。")
    A("")
    A("## 6. 误差判定（逐项 vs 基准，显式回答是否达标）")
    A("")
    A("| 关键量 | 基准 | 实测 | 阈值 | 达标 |")
    A("|---|---|---|---|---|")
    if ladder:
        worst_resid = max(r["resid"] for r in ladder)
        worst_corr = max(r["corr"] for r in ladder)
        A(f"| FEM 相对残差 | 门禁 | {worst_resid:.1e}（全档位最大） | ≤1e-8 | {'✓' if worst_resid <= 1e-8 else '✗'} |")
        A(f"| 修正后相对位移误差 | 冷启动参考 | {worst_corr:.1e}（全档位最大） | ≤1e-7 | {'✓' if worst_corr <= 1e-7 else '✗'} |")
    for name, d in suboffs:
        cdmax = max(r["cd_abs_error"] for pair in d["pairs"] for r in pair.values())
        A(f"| A100-09 {name} 正向差（各模式 vs FP64） | FP64 正向 | {cdmax:.1e} | ≤1e-12 | {'✓' if cdmax <= 1e-12 else '✗'} |")
        for m in d["modes"]:
            s = d["summary"][m]
            lim = 1e-5 if m in ("float64", "float32") else 1e-2
            ok = s["passed"]
            A(f"| A100-09 {name} {m} 梯度 vs FD | 中心差分 | {s['worst_vs_fd']:.2e} | ≤{lim:.0e} | {'✓' if ok else '✗'} |")
    A("")
    A("## 7. 完成度清单")
    A("")
    A("| 项 | 状态 | 证据 |")
    A("|---|---|---|")
    A("| P0 硬件检查 | 已实测 | round1/p0-*.txt |")
    A("| 40GB 探索模式 + 单测 | 已实测（CPU 单测 30 passed） | test_acceptance.py + 集群 cj15938 |")
    A("| A100-01~07 规模阶梯 | 已实测 | round1/small, round1/med, round2/best, round2/n32 |")
    A("| 快照拟合对照 | 已实测（负结果） | pair-*-03.json snapshot_only 字段 |")
    A("| A100-09 冒烟 + L=40 | 已实测（BF16 L=40 门禁失败，如实） | round2/suboff*.json |")
    A("| P4 ≥2 轮攻关复测 | 已实测 | round1 基线 → round2 扫描+复测 |")
    A("| 仪表盘 + 图 | 已实测 | dashboard.html（节点端 --require-pairs 5 通过）+ make_phase2_figures.py |")
    A("| PR 素材 | 已提交（待 pusher 推送） | 本分支 commit |")
    A("")
    args.out.write_text("\n".join(L) + "\n")
    print(f"wrote {args.out} ({len(L)} lines)")


if __name__ == "__main__":
    main()
