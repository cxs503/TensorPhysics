"""Offline evidence dashboard; never substitutes utilization estimates for counters."""
import html
import json
import statistics
import sys
import numpy as np
from pathlib import Path

root=Path(sys.argv[1])
rows=[]
for p in sorted(root.glob("*.json")):
    if p.name.startswith(("profiled","ncu-")): continue
    payload=json.loads(p.read_text())
    if payload.get("schema")!="tensor-a100-demo/1": continue
    for r in payload["records"]:
        rows.append((p.name,r))
def esc(v): return html.escape(str(v))
def paired():
    pairs={}
    for name,r in rows:
        if name.startswith("pair-"):
            key=name.split("-")[1]
            pairs.setdefault(key,{})[r["mode"]]=r
    ratios=[]
    for d in pairs.values():
        if set(d)!={"03","04"}: continue
        a,b=d["03"],d["04"]
        if "A100" not in a["hardware"]: continue
        keys=("seed","mesh","group","width","steps_per_group","timed_solves","train_steps","hardware")
        if any(a[k]!=b[k] for k in keys): continue
        if max(a["max_relative_residual"],b["max_relative_residual"])>1e-8: continue
        if not a.get("raw_fields") or not b.get("raw_fields"): continue
        with np.load(root/a["raw_fields"],allow_pickle=False) as aa, np.load(root/b["raw_fields"],allow_pickle=False) as bb:
            if not np.array_equal(aa["parameters"],bb["parameters"]): continue
            x,y=aa["displacement"],bb["displacement"]
            if np.max(np.linalg.norm(x-y,axis=1)/np.linalg.norm(x,axis=1))>1e-7: continue
        if not np.allclose(a["holdout_relative_l2"],b["holdout_relative_l2"],rtol=.05,atol=.005): continue
        ratios.append(a["elapsed_s"]/b["elapsed_s"])
    return statistics.median(ratios) if ratios else None
ratio=paired()
items=[]
for name,r in rows:
    items.append("<tr>"+"".join("<td>"+esc(v)+"</td>" for v in
      (name,r["hardware"],r["mode"],r["dofs"],r["timed_solves"],r["train_steps"],
       f'{r["elapsed_s"]:.4f}',f'{r["max_relative_residual"]:.2e}',
       r["holdout_relative_l2"],r["peak_allocated_bytes"] if r["peak_allocated_bytes"] is not None else "N/A"))+"</tr>")
files=[]
for name in ("telemetry.csv","overlap.nsys-rep","nsys-stats.txt","available-metrics.txt","ncu-01.ncu-rep","ncu-02.ncu-rep","gpu.txt","env.txt"):
    if (root/name).exists(): files.append(f'<li><a href="{name}">{name}</a></li>')
(root/"dashboard.html").write_text("""<!doctype html><html lang="en"><meta charset="utf-8"><title>Tensor A100 evidence</title>
<style>body{font:15px system-ui;margin:32px;color:#172b43;background:#f4f7fa}h1{font-size:28px}table{border-collapse:collapse;background:white}th,td{padding:9px 12px;border-bottom:1px solid #dce4ed;text-align:left}th{background:#dde7f0}.scroll{overflow:auto}</style>
<h1>Tensor A100 Full-Compute experiment</h1><p>Matched serial/parallel median timing ratio: """+
esc(f"{ratio:.3f}×" if ratio else "Not measured")+"""</p>
<p>Timing ratio is provisional until field equivalence, held-out model quality, and actual overlap are independently reviewed. CPU data is correctness evidence only. No inferred pipeline utilization or energy.</p>
<div class="scroll"><table><thead><tr><th>Run</th><th>Hardware</th><th>Mode</th><th>DOF</th><th>Solves</th><th>Updates</th><th>Seconds</th><th>Residual</th><th>Holdout error</th><th>Peak allocated bytes</th></tr></thead><tbody>"""+
"".join(items)+"</tbody></table></div><h2>Raw hardware evidence</h2><ul>"+"".join(files)+"</ul></html>")
