"""Audit figures for m35424 (independent reviewer): mode curve + convergence,
plotted from the reviewer's OWN indep_results.json (not the R2 artifacts)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = json.load(open("indep_results.json"))
ref_curve = d["ref_first_principles"]["mode_curve"]
num_curve = d["indep_got"]["mode_curve"]
conv = d["indep_convergence_n2"]

fig, ax = plt.subplots(figsize=(7, 4.5))
ns = sorted(int(k) for k in ref_curve)
ax.plot(ns, [ref_curve[str(n)] for n in ns], "o-",
        label="first-principles ref  (n$^2$-1) D$_{eff}$/R$^3$")
ax.plot(ns, [num_curve[str(n)] for n in ns], "s--",
        label="reviewer independent ring eigenvalue (N=192)")
ax.set_xlabel("circumferential wave number n")
ax.set_ylabel("critical pressure p$_n$ [Pa]")
ax.set_yscale("log")
ax.grid(True, which="both", alpha=0.3)
ax.set_title("TP-CYLSHELL-EXT-PRESS audit (m35424): mode curve, min at n=2")
ax.annotate(f"n=2: {num_curve['2']:.1f} Pa", xy=(2, num_curve["2"]),
            xytext=(2.7, num_curve["3"] * 0.3),
            arrowprops=dict(arrowstyle="->", color="k"))
ax.legend()
fig.tight_layout()
fig.savefig("audit_mode_curve.png", dpi=140)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4.5))
Ns = sorted(int(k) for k in conv)
errs = [abs(conv[str(N)]["rel_err"]) for N in Ns]
ax.loglog(Ns, errs, "o-", label="reviewer |p_cr(N)/ref - 1|")
ref_line = [errs[0] * (Ns[0] / N) ** 2 for N in Ns]
ax.loglog(Ns, ref_line, "k--", label="O(1/N$^2$) reference slope")
ax.axhline(0.02, color="r", ls=":", label="tolerance 2%")
ax.set_xlabel("number of ring segments N")
ax.set_ylabel("relative error vs first-principles ref")
ax.grid(True, which="both", alpha=0.3)
ax.set_title("TP-CYLSHELL-EXT-PRESS audit (m35424): convergence (n=2)")
ax.legend()
fig.tight_layout()
fig.savefig("audit_convergence.png", dpi=140)
plt.close(fig)
print("figures written")
