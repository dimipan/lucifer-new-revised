"""Fig.: Discovery under the random-item protocol, both clients.
(a) RL exploration query accuracy over training, (b) planner query accuracy over
episodes within a trial, (c) +D mission success against the no-Discovery row.
Usage: python make_discovery_figure.py RL_ROOT PLANNER_ROOT OUT.pdf
"""
import sys, glob, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
rl, pl, out = sys.argv[1], sys.argv[2], sys.argv[3]
BLUE, ORANGE, AQUA, GRAY, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#1f1f1e", "#6b6a66"
S = {  # label: (colour, linestyle, marker)
    "No Discovery":           (GRAY,   "-",  None),
    "Protocol given":     (BLUE,   "-",  None),
    "Feedback only":      (ORANGE, "-",  None),
    "Feedback only, no cross-episode memory": (ORANGE, ":",  None),
    "Rule, feedback only":    (AQUA,   "--", None),
}
plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.5})
def rl_curve(pattern, variant):
    f = glob.glob(f"{rl}/{pattern}/learning_curves.csv")[0]
    d = pd.read_csv(f); d = d[d.variant == variant]
    return d.episode_end.values, d.exploration_query_accuracy_pct.values
rl_rows = {
    "No Discovery":           ("no_discovery_reference/condition_R*", "Baseline"),
    "Protocol given":     ("gemma2*/condition_A_*real", "+D"),
    "Feedback only":      ("gemma2*/condition_B_*real", "+D"),
    "Feedback only, no cross-episode memory": ("gemma2*/condition_B_*real_no_cross_episode", "+D"),
    "Rule, feedback only":    ("*/condition_B_*rule", "+D"),
}
def pl_curve(folder):
    if folder == "condition_R":
        e = pd.read_csv(f"{pl}/condition_R/planner_episodes.csv"); e = e[e.variant == "Baseline"]
        g = e.groupby("episode")[["collected", "query_attempts"]].sum()
        return g.index.values + 1, 100 * g.collected / g.query_attempts
    d = pd.read_csv(f"{pl}/{folder}/planner_decisions.csv"); d = d[d.variant == "+D"]
    g = d.groupby("episode").correct.mean() * 100
    return g.index.values + 1, g.values
pl_rows = {"No Discovery": "condition_R", "Protocol given": "condition_A_gemma2_latest",
           "Feedback only": "condition_B_gemma2_latest",
           "Feedback only, no cross-episode memory": "condition_B_gemma2_latest_no_cross_episode",
           "Rule, feedback only": "condition_B_rule"}
fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.15), gridspec_kw=dict(width_ratios=[1.15, 1.15, 1]))
for lab, (pat, var) in rl_rows.items():
    x, y = rl_curve(pat, var); c, ls, _ = S[lab]
    ax[0].plot(x, y, color=c, ls=ls, lw=1.4 if ls == "-" else 1.2, label=lab, zorder=3 if "Rule" in lab else 2)
ax[0].set(xlabel="Training episode (50-episode bins)", ylabel="Query accuracy (%)", ylim=(-3, 103), xlim=(0, 1000))
ax[0].set_title("(a) Hierarchical RL client", loc="left", fontsize=8, color=INK)
for lab, folder in pl_rows.items():
    x, y = pl_curve(folder); c, ls, _ = S[lab]
    ax[1].plot(x, y, color=c, ls=ls, lw=1.4 if ls == "-" else 1.2, zorder=3 if "Rule" in lab else 2)
ax[1].set(xlabel="Episode within run", ylim=(-3, 103), xlim=(1, 40))
ax[1].set_title("(b) A$^\\star$ planner client", loc="left", fontsize=8, color=INK)
# (c) +D mission success, both clients
m = pd.read_csv(f"{rl}/all_conditions_run_metrics.csv")
def rl_msr(c, a, mm, v): return m[(m.condition == c) & (m.advisor == a) & (m.memory_mode == mm) & (m.variant == v)].MSR
def pl_msr(folder, v): r = pd.read_csv(f"{pl}/{folder}/planner_runs.csv"); return r[r.variant == v].MSR
groups = [("No Discovery", rl_msr("R", "none", "memory", "Baseline"), pl_msr("condition_R", "Baseline")),
          ("Protocol given", rl_msr("A", "real", "memory", "+D"), pl_msr("condition_A_gemma2_latest", "+D")),
          ("Feedback only", rl_msr("B", "real", "memory", "+D"), pl_msr("condition_B_gemma2_latest", "+D")),
          ("Rule, feedback only", rl_msr("B", "rule", "memory", "+D"), pl_msr("condition_B_rule", "+D"))]
w = 0.19
for i, (lab, r, p) in enumerate(groups):
    c = S[lab][0]
    for j, vals in enumerate((r, p)):
        xpos = j + (i - 1.5) * (w + 0.02)
        ax[2].bar(xpos, vals.mean(), w, color=c, edgecolor="white", linewidth=0.6, zorder=2)
        ax[2].errorbar(xpos, vals.mean(), yerr=vals.std(), color=INK, lw=0.6, capsize=1.5, zorder=3)
ax[2].set_xticks([0, 1], ["RL client", "Planner"]); ax[2].set(ylabel="Mission success, +D (%)", ylim=(0, 105))
ax[2].set_title("(c) Mission consequence", loc="left", fontsize=8, color=INK); ax[2].grid(axis="x", visible=False)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.04), handlelength=2.2, columnspacing=1.2)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(out, bbox_inches="tight"); fig.savefig(out.replace(".pdf", ".png"), dpi=220, bbox_inches="tight")
print("saved", out)
