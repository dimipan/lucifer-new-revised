"""Recompute the numbers quoted in the paper from the result files. With --tex, also check
that each appears in the manuscript exactly as printed.

Usage:
  python check_numbers.py RL_ROOT PLANNER_ROOT SENSITIVITY_CSV GROUNDING_SWEEP_DIR [--tex main.tex]
    RL_ROOT              full_gemma2_v53 (run_discovery.py output)
    PLANNER_ROOT         planner_v53 (run_planner_discovery.py output)
    SENSITIVITY_CSV      sensitivity.csv (run_sensitivity.py output)
    GROUNDING_SWEEP_DIR  sweep_results_ground (original grounding sweep)
Prints one line per value. With --tex, exits non-zero if any value is missing from the text.
"""
import sys, re
import numpy as np, pandas as pd
from scipy import stats

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("rl"); ap.add_argument("planner"); ap.add_argument("sensitivity"); ap.add_argument("signal_sweep")
ap.add_argument("--tex", default=None)
cli = ap.parse_args()
RL, PL, SENS, GS = cli.rl, cli.planner, cli.sensitivity, cli.signal_sweep
flat = re.sub(r"\s+", " ", open(cli.tex).read()) if cli.tex else ""
checks = []

def f1(x): return f"{x:.1f}"
def pm(m, s, d=1): return f"${m:.{d}f}\\pm{s:.{d}f}$"
def want(label, text):
    checks.append((label, text, text in flat))

# ---------------- RL client, v5.3 runs
m = pd.read_csv(f"{RL}/all_conditions_run_metrics.csv")
def rl(c, a, v, mm="memory"):
    return m[(m.condition == c) & (m.advisor == a) & (m.memory_mode == mm) & (m.variant == v)]
rows = {"Baseline": rl("R", "none", "Baseline"), "+G": rl("R", "none", "+G-constraint"),
        "+D": rl("A", "real", "+D"), "+G+D": rl("A", "real", "+G+D"),
        "+Full": rl("R", "none", "+G-full"), "+Full+D": rl("A", "real", "+G-full+D")}
for name, g in rows.items():
    for k in ("MSR", "EQA", "SMS"):
        want(f"Table III RL {name} {k}", pm(g[k].mean(), g[k].std()))
fb = {"B": rl("B", "real", "+D"), "B-nomem": rl("B", "real", "+D", "no-cross-episode"),
      "Rule": rl("B", "rule", "+D"), "Rule-nomem": rl("B", "rule", "+D", "no-cross-episode")}
for name, g in fb.items():
    want(f"Feedback table RL {name} EQA", pm(g.EQA.mean(), g.EQA.std()))
    want(f"Feedback table RL {name} MSR", pm(g.MSR.mean(), g.MSR.std()))
want("RL HCR Baseline", pm(rows["Baseline"].HCR.mean(), rows["Baseline"].HCR.std(), 3))
want("RL HCR +D", pm(rows["+D"].HCR.mean(), rows["+D"].HCR.std(), 3))

def paired(a, b, k):
    x = a.set_index("run")[k] - b.set_index("run")[k]
    mu = x.mean(); h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return mu, mu - h, mu + h
for k in ("MSR", "SMS", "EQA"):
    a = rows["+G+D"].set_index("run")[k] - rows["+D"].set_index("run")[k]
    b = rows["+G"].set_index("run")[k] - rows["Baseline"].set_index("run")[k]
    x = a - b; mu = x.mean(); h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    want(f"Interaction {k}", f"[{mu - h:.2f},{mu + h:.2f}]")

# ---------------- planner, v5.3 runs
def pl(folder, v):
    r = pd.read_csv(f"{PL}/{folder}/planner_runs.csv"); return r[r.variant == v]
for name, (folder, v) in {"Baseline": ("condition_R", "Baseline"), "+D": ("condition_A_gemma2_latest", "+D"),
                          "B +D": ("condition_B_gemma2_latest", "+D"), "Rule +D": ("condition_B_rule", "+D")}.items():
    g = pl(folder, v)
    want(f"Planner {name} MSR", pm(g.MSR.mean(), g.MSR.std()))
g = pl("condition_A_gemma2_latest", "+D"); want("Planner +D SMS", pm(g.SMS.mean(), g.SMS.std()))
g = pl("condition_B_gemma2_latest", "+D"); want("Planner B EQA", pm(g.query_accuracy.mean(), g.query_accuracy.std()))

# ---------------- sensitivity
d = pd.read_csv(SENS)
def sm(client, sweep, variant, value):
    return d[(d.client == client) & (d.sweep == sweep) & (d.variant == variant) & (d.value == value)].MSR.mean()
for p, txt in ((0.04, "3.6"), (0.1, "26.6"), (0.2, "69.4"), (0.4, "98.4")):
    want(f"Sensitivity planner p={p}", f1(sm("Planner", "disc", "+G+D", p)))
for b in (5, 10, 15, 20):
    want(f"Budget b={b}", f1(sm("Planner", "budget", "Baseline", b)))
want("Prior weight 1 +Full", f1(sm("RL", "prior", "+G-full", 1)))

# ---------------- grounding sweep EQA without Discovery (appendix table)
gm = pd.read_csv(f"{GS}/sweep_run_metrics.csv")
for v, label in (("Baseline", "Baseline"), ("+G-constraint", "+Constraint"), ("+G-full", "+Full")):
    g = gm[gm.variant == v]
    col = "EQA" if "EQA" in g else [c for c in g.columns if "EQA" in c][0]
    want(f"Signal table {label} EQA", pm(g[col].mean(), g[col].std()))

if not cli.tex:
    for label, text, _ in checks:
        print(f"{label:34s} {text}")
    print(f"\n{len(checks)} values")
    sys.exit(0)
bad = 0
for label, text, ok in checks:
    print(("OK   " if ok else "MISS ") + f"{label:34s} {text}")
    bad += not ok
print(f"\n{len(checks) - bad}/{len(checks)} values found in the manuscript")
sys.exit(1 if bad else 0)
