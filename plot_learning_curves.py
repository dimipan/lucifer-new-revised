"""
Learning-curve plots from a sweep's per-episode log (sweep_episodes.csv).

Produces:
  learning_curves_combined.png  -- all agents' MSR curves on ONE axis
  learning_curves_grid.png      -- one panel per agent (MSR + collisions)
  safety_curves_combined.png    -- all agents' collisions/episode on one axis

Success is 0/1 per episode, so curves are rolling means (default window 50).
When multiple runs are present, the line is the across-run mean and a shaded
band shows +-1 std.

Usage:
  python plot_learning_curves.py                          # reads sweep_results/
  python plot_learning_curves.py --in study_results --window 40
  python plot_learning_curves.py --metric success --out-dir plots
"""

import argparse, csv, os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# stable colour/order per variant (consistent across figures)
ORDER = ["Baseline", "+G-constraint", "+G-prior", "+G-pot", "+G-full", "C1-coupled"]
COLORS = {
    "Baseline": "#888888", "+G-constraint": "#1f77b4", "+G-prior": "#2ca02c",
    "+G-pot": "#ff7f0e", "+G-full": "#d62728", "C1-coupled": "#9467bd",
}
FALLBACK = ["#17becf", "#bcbd22", "#e377c2", "#8c564b"]


def load(path):
    rows = list(csv.DictReader(open(path)))
    data = defaultdict(lambda: defaultdict(dict))  # variant -> run -> ep -> row
    for r in rows:
        data[r["variant"]][int(r["run"])][int(r["episode"])] = r
    return data


def roll(x, w):
    if len(x) < w:
        return np.convolve(x, np.ones(len(x)) / max(1, len(x)), mode="valid")
    return np.convolve(x, np.ones(w) / w, mode="valid")


def curve(data, variant, field, w):
    """Return (episodes, mean, std) of the rolling field across runs."""
    runs = data[variant]
    per_run = []
    for run in sorted(runs):
        eps = sorted(runs[run])
        vals = np.array([float(runs[run][e][field]) for e in eps])
        per_run.append(roll(vals, w))
    L = min(len(c) for c in per_run)
    M = np.stack([c[:L] for c in per_run])
    x = np.arange(L) + (w if L == len(per_run[0]) - w + 1 else 0)
    return np.arange(L), M.mean(0), M.std(0)


def color(variant, i):
    return COLORS.get(variant, FALLBACK[i % len(FALLBACK)])


def ordered_variants(data):
    present = [v for v in ORDER if v in data]
    present += [v for v in data if v not in present]
    return present


def combined(data, field, ylabel, title, out, w, pct=True):
    plt.figure(figsize=(9, 5.5))
    for i, v in enumerate(ordered_variants(data)):
        x, m, s = curve(data, v, field, w)
        y = 100 * m if pct else m
        ys = 100 * s if pct else s
        c = color(v, i)
        plt.plot(x, y, label=v, color=c, lw=2)
        if (s > 0).any():
            plt.fill_between(x, y - ys, y + ys, color=c, alpha=0.15)
    plt.xlabel(f"Episode (rolling mean, window {w})")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend(frameon=False, ncol=2, fontsize=9)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  wrote {out}")


def grid(data, w, out):
    vs = ordered_variants(data)
    n = len(vs)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 3.2 * rows),
                             squeeze=False)
    for i, v in enumerate(vs):
        ax = axes[i // cols][i % cols]
        c = color(v, i)
        x, m, _ = curve(data, v, "success", w)
        ax.plot(x, 100 * m, color=c, lw=2)
        ax.set_title(v, fontsize=11)
        ax.set_ylim(-3, 103)
        ax.set_ylabel("MSR (%)", color=c)
        ax.grid(alpha=0.25)
        ax2 = ax.twinx()
        xc, mc, _ = curve(data, v, "collisions", w)
        ax2.plot(xc, mc, color="crimson", lw=1.2, ls="--", alpha=0.7)
        ax2.set_ylabel("coll/ep", color="crimson")
        ax2.set_ylim(bottom=0)
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    fig.suptitle(f"Per-agent learning (MSR solid, collisions dashed; window {w})",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="indir", default="sweep_results")
    ap.add_argument("--file", default="sweep_episodes.csv")
    ap.add_argument("--window", type=int, default=50)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    out_dir = args.out_dir or args.indir
    os.makedirs(out_dir, exist_ok=True)
    data = load(os.path.join(args.indir, args.file))
    print(f"loaded {len(data)} variants from {args.indir}/{args.file}")
    combined(data, "success", "Mission Success Rate (%)",
             "Learning curves: mission success", 
             os.path.join(out_dir, "learning_curves_combined.png"), args.window)
    combined(data, "collisions", "Collisions per episode",
             "Safety curves: collisions", 
             os.path.join(out_dir, "safety_curves_combined.png"), args.window, pct=False)
    grid(data, args.window, os.path.join(out_dir, "learning_curves_grid.png"))


if __name__ == "__main__":
    main()
