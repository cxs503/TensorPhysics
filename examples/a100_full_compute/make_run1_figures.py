"""Generate run-1 figures from fetched evidence (zero hand-copy).

Reads the CPU campaign archives and the frozen reference record, writes
PNG figures plus a figures-manifest JSON. All numbers are injected from
the JSON sources; nothing is typed by hand.

Usage: python3 make_run1_figures.py <evidence-dir> <out-dir>
  <evidence-dir> contains:
    cpu-campaign/mesh-8-04.json   (field archive, mode 04, n=8)
    cpu-campaign/cpu-verification.json
    frozen-cpu-verification.json (the README frozen record, copied in)
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def node_coords(n):
    """Structured hex mesh node coordinates.

    TensorFEM order: index = k*(ny+1)*(nx+1) + j*(nx+1) + i (i fastest).
    """
    m = n + 1
    ax = np.linspace(0.0, 1.0, m)
    ii, jj, kk = np.meshgrid(np.arange(m), np.arange(m), np.arange(m), indexing="ij")
    flat = (kk * m * m + jj * m + ii).ravel()
    coords = np.empty((m ** 3, 3))
    coords[flat] = np.column_stack((ax[ii.ravel()], ax[jj.ravel()], ax[kk.ravel()]))
    return coords


def fig_field(archive, out):
    """Displacement magnitude on the z=0.5 mid-plane (n=8, mode 04)."""
    rec = json.load(open(archive))["records"][0]
    npz = np.load(archive.parent / rec["raw_fields"])
    disp = np.asarray(npz["displacement"], dtype=np.float64)  # [cases, nodes*3]
    n = int(round((disp.shape[1] / 3) ** (1 / 3))) - 1
    disp = disp.reshape(disp.shape[0], -1, 3)
    coords = node_coords(n)
    m = n + 1
    plane = (coords[:, 2] == 0.5)
    idx = np.where(plane)[0]
    mag = np.linalg.norm(disp[0][idx], axis=1).reshape(m, m)
    X, Y = np.meshgrid(np.linspace(0, 1, m), np.linspace(0, 1, m))
    fig, ax = plt.subplots(figsize=(6, 5))
    cs = ax.pcolormesh(X, Y, mag, shading="auto", cmap="viridis")
    fig.colorbar(cs, ax=ax, label="|u| (nondimensional)")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title(f"Case 0 displacement magnitude, z=0.5 plane (n={n}, mode 04)")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(out / "fig1-displacement-field.png", dpi=140)
    plt.close(fig)
    return {"file": "fig1-displacement-field.png",
            "caption": "Case 0 位移幅值云图（z=0.5 中面，n=8，模式 04，CPU 复现）",
            "max_magnitude": float(mag.max())}


def fig_iterations(new, frozen, out):
    """Cold CG vs hybrid vs snapshot iteration totals, both meshes."""
    def rows(src):
        return {f"{r['n']}-{r['mode']}": r for r in src["runs"]}
    a, b = rows(new), rows(frozen)
    keys = ["4-03", "4-06", "8-03", "8-06"]
    labels = ["n=4 mode03", "n=4 mode06", "n=8 mode03", "n=8 mode06"]
    x = np.arange(len(keys))
    w = 0.27
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for off, name, key in ((-w, "cold CG", "cold_steps"), (0, "hybrid", "hybrid_steps"),
                           (w, "snapshot only", "snapshot_steps")):
        vals_new = [a[k][key] for k in keys]
        vals_frz = [b[k][key] for k in keys]
        ax.bar(x + off, vals_new, w, label=f"{name} (this run)")
        ax.plot(x + off, vals_frz, "k--o", ms=4, lw=1, label=f"{name} (frozen)"
                if off == -w else None)
    ax.set_xticks(x, labels)
    ax.set_ylabel("total CG iterations (32 holdouts)")
    ax.set_title("Iteration totals: this n330 (loongarch64) run vs frozen CPU record")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "fig2-iterations.png", dpi=140)
    plt.close(fig)
    return {"file": "fig2-iterations.png",
            "caption": "迭代总数对照：本次 n330(loongarch64) 复现（柱）vs 冻结 CPU 记录（虚线）"}


def fig_errors(new, frozen, out):
    """Corrected error vs raw error vs acceptance thresholds."""
    def rows(src):
        return {f"{r['n']}-{r['mode']}": r for r in src["runs"]}
    a, b = rows(new), rows(frozen)
    keys = ["4-03", "4-06", "8-03", "8-06"]
    labels = ["n=4 mode03", "n=4 mode06", "n=8 mode03", "n=8 mode06"]
    x = np.arange(len(keys))
    w = 0.2
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for off, name, key in ((-1.5 * w, "raw L2 (new)", "raw_max"),
                           (-0.5 * w, "corrected (new)", "corrected_max"),
                           (0.5 * w, "raw L2 (frozen)", "raw_max"),
                           (1.5 * w, "corrected (frozen)", "corrected_max")):
        vals = [a[k][key] if "new" in name else b[k][key] for k in keys]
        ax.bar(x + off, vals, w, label=name)
    ax.axhline(1e-7, color="r", ls=":", lw=1, label="acceptance 1e-7")
    ax.set_yscale("log")
    ax.set_xticks(x, labels)
    ax.set_ylabel("max relative error (log)")
    ax.set_title("Holdout errors vs acceptance threshold")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "fig3-errors.png", dpi=140)
    plt.close(fig)
    return {"file": "fig3-errors.png",
            "caption": "留出集误差（对数轴）与验收阈值 1e-7 对照"}


def main():
    ev, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    new = json.load(open(ev / "cpu-campaign" / "cpu-verification.json"))
    frozen = json.load(open(ev / "frozen-cpu-verification.json"))
    manifest = {
        "fig1": fig_field(ev / "cpu-campaign" / "mesh-8-04.json", out),
        "fig2": fig_iterations(new, frozen, out),
        "fig3": fig_errors(new, frozen, out),
    }
    (out / "figures-manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps(manifest, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
