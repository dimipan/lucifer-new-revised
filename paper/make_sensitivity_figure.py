"""Fig.: sensitivity sweeps. Usage: python make_sensitivity_figure.py sensitivity.csv out.pdf"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = pd.read_csv(sys.argv[1]); out = sys.argv[2]
BLUE, ORANGE, AQUA, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#1f1f1e", "#6b6a66"
plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.5})
def series(client, sweep, variant, col="MSR"):
    g = d[(d.client == client) & (d.sweep == sweep) & (d.variant == variant)].groupby("value")[col]
    return g.mean().index.values, g.mean().values, g.std().values
fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.1))
# (a) Discovery accuracy
for client, c, lab in (("Planner", BLUE, "Planner +G+D"), ("RL", ORANGE, "RL +G+D")):
    x, y, e = series(client, "disc", "+G+D")
    ax[0].errorbar(100 * x, y, yerr=e, color=c, lw=1.4, marker="o", ms=3, capsize=1.5, label=lab)
pp = np.linspace(0.02, 1, 100)
ax[0].plot(100 * pp, 100 * (1 - (1 - pp) ** 10) ** 3, color=MUTED, ls=":", lw=1, label=r"$[1-(1-p)^{10}]^3$")
ax[0].set(xlabel="Simulated Discovery accuracy $p$ (%)", ylabel="Mission success (%)", ylim=(-3, 105))
ax[0].set_title("(a) Discovery accuracy", loc="left", fontsize=8, color=INK)
ax[0].legend(frameon=False, loc="center right", fontsize=6.5)
# (b) query budget, planner without Discovery
x, y, e = series("Planner", "budget", "Baseline")
ax[1].errorbar(x, y, yerr=e, color=BLUE, lw=1.4, marker="o", ms=3, capsize=1.5, label="Planner, no Discovery")
bb = np.linspace(4, 21, 100)
ax[1].plot(bb, 100 * (bb / 26) ** 3, color=MUTED, ls=":", lw=1, label=r"$(b/26)^3$")
ax[1].axvline(10, color=MUTED, lw=0.6, ls="--"); ax[1].text(10.3, 55, "study setting", color=MUTED, fontsize=6.5)
ax[1].set(xlabel="Queries per location $b$", ylim=(-3, 105)); ax[1].legend(frameon=False, loc="upper left", fontsize=6.5)
ax[1].set_title("(b) Query budget", loc="left", fontsize=8, color=INK)
# (c) prior weight, RL
for v, c, lab in (("+G-prior", AQUA, "+Prior"), ("+G-full", ORANGE, "+Full")):
    x, y, e = series("RL", "prior", v)
    ax[2].errorbar(x, y, yerr=e, color=c, lw=1.4, marker="o", ms=3, capsize=1.5, label=lab)
ax[2].set_xscale("log"); ax[2].set_xticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
ax[2].axvline(5, color=MUTED, lw=0.6, ls="--"); ax[2].text(5.3, 65, "study setting", color=MUTED, fontsize=6.5)
ax[2].set(xlabel="Route-prior weight", ylim=(0, 70)); ax[2].legend(frameon=False, loc="lower right", fontsize=6.5)
ax[2].set_title("(c) Prior weight (RL)", loc="left", fontsize=8, color=INK)
fig.tight_layout(); fig.savefig(out, bbox_inches="tight"); fig.savefig(out.replace(".pdf", ".png"), dpi=220, bbox_inches="tight")
print("saved", out)
