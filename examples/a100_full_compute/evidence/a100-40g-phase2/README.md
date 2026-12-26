# A100 40GB Phase 2 证据（explore-40g 探索模式）

本目录为**脱敏摘要**：无 IP/主机名/账号/UUID/序列号/站点路径。
大文件（nsys-rep、sqlite、npz 场档案、完整 nsys-stats）留在 a100 节点侧
归档目录，以 `round1-sha256.txt` / `round2-sha256.txt` 清单为准。

- `round1/`：P0 硬件检查（p0-*.txt）+ small（N=12/CASES=32/G=4/S=8）+
  med（N=24/CASES=64/G=8/S=16，含 600 s 浸泡）计时记录、调优表、
  nsys 内核摘要（tmp/nsys-stats-*-head.txt）、trace-overlap、dashboard。
- `round2/`：A100-09（冒烟/L=40/L=60）+ P4 扫描（tune-*.json）+
  best（N=24/CASES=128/G=32/b=32/ce=16 复测，5 对 03/04 + nsys）+
  n32（N=32/CASES=128 网格升级）。
- `cpu/`：CPU 正确性链（cj15938，n330）：cpu_campaign 32 留出 × 2 网格、
  smoke、A100-09 CPU（float64/float32）。
- `figures/`：make_phase2_figures.py 生成的仪表盘图（证据 JSON → PNG）。

所有 GPU 记录带 `acceptance_mode=explore-40g` 与实测显存；
**40GB 探索结果不构成 80GB SXM 验收**（strict-80g 门禁不变）。

报告：`../../REPORT-phase2.md`（gen_phase2_report.py 程序化注入，零手抄）。
