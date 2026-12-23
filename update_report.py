"""Update report.json with figures."""
import json
import base64
import os

report_path = 'docs/m34734/report.json'
figures_dir = 'artifacts/m34734/figures'

with open(report_path, 'r') as f:
    report = json.load(f)

figures = []
for i in range(1, 4):
    path = os.path.join(figures_dir, f'fig{i}.png')
    with open(path, 'rb') as f:
        b64 = base64.b64encode(f.read()).decode('utf-8')
    captions = [
        "Squat vs Velocity Squared (h=20m)",
        "Bank Effect Lateral Force vs Distance",
        "Safety Envelope: Squat vs Speed"
    ]
    figures.append({"name": f"fig{i}", "caption": captions[i-1], "png_base64": b64})

report["figures"] = figures
report["markdown"] = report["markdown"].replace(
    "No figures generated for this kernel verification task. The verification is based on numerical tests and analytical comparisons.",
    "Figures generated from verification runs:\n\n" + "\n\n".join([f"![{f['name']}]({f['name']})\n\n**{f['caption']}**" for f in figures])
)

with open(report_path, 'w') as f:
    json.dump(report, f, indent=2)

print("Report updated successfully.")
