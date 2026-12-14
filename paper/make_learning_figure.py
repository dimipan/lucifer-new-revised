"""Fig.: RL learning and collision curves for the grounding variants and the coupled client C1.
Usage: python make_learning_figure.py sweep_episodes.csv out.pdf"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = pd.read_csv(sys.argv[1]); out = sys.argv[2]
INK, MUTED, GRAY = "#1f1f1e", "#6b6a66", "#8a8984"
V = [("Baseline", "Baseline", GRAY, "-"), ("+G-constraint", "+Constraint", "#2a78d6", "-"),
     ("+G-prior", "+Prior", "#1baf7a", "-"), ("+G-pot", "+Potential", "#eda100", "-"),
     ("+G-full", "+Full", "#eb6834", "-"), ("C1-coupled", "C1 (coupled)", "#6250d6", "--")]
plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.5})
fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.2))
W = 50
for key, lab, c, ls in V:
    g = d[d.variant == key]
    if g.empty: continue
    s = g.pivot_table(index="episode", columns="run", values="success").sort_index()
    msr = 100 * s.rolling(W, min_periods=1).mean().mean(axis=1)
    ax[0].plot(msr.index, msr.values, color=c, ls=ls, lw=1.3, label=lab)
    g = g.assign(hc=np.where(g.success == 1, g.collisions, np.nan))
    h = g.pivot_table(index="episode", columns="run", values="hc", dropna=False).sort_index()
    num = h.fillna(0).rolling(W, min_periods=1).sum(); den = h.notna().astype(float).rolling(W, min_periods=1).sum()
    hcr = (num.sum(axis=1) / den.sum(axis=1).replace(0, np.nan))
    ax[1].plot(hcr.index, hcr.values, color=c, ls=ls, lw=1.3)
ax[0].set(xlabel="Training episode", ylabel=f"Mission success, trailing {W} (%)", xlim=(0, 1000), ylim=(0, 100))
ax[0].set_title("(a) Learning curves", loc="left", fontsize=8, color=INK)
ax[1].set(xlabel="Training episode", ylabel="Collisions per successful mission", xlim=(0, 1000))
ax[1].set_title("(b) Hazard collisions in successful missions", loc="left", fontsize=8, color=INK)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.04), handlelength=2.2)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(out, bbox_inches="tight")
fig.savefig(out.replace(".pdf", ".png"), dpi=220, bbox_inches="tight"); print("saved", out)
