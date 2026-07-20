#!/usr/bin/env python3
"""
Comprehensive plotting and ETT analysis for the LUCIFER grounding sweep.

Expected files inside --in:
  sweep_summary.csv
  sweep_run_metrics.csv
  sweep_episodes.csv          optional but strongly recommended
  sweep_per_config.csv        optional

The script deliberately generates many separate figures so that publication
figures can be selected later without rerunning training.

ETT policy
----------
A run reaches the threshold when its rolling-W mission success rate is at
least tau. ETT is the ENDPOINT episode count of the first qualifying window.

Primary ETT reporting:
  ETT_hit       mean +/- std among runs that reached the threshold
  THR           threshold hit rate: percentage of runs that reached

Secondary audit reporting:
  rETT          restricted ETT over the episode budget; non-hits contribute N
  cETT          legacy censored ETT; non-hits contribute N+1

Do not report the conditional ETT without THR.

Examples:
  python plot_grounding_sweep.py --in sweep_results_aligned
  python plot_grounding_sweep.py --in sweep_results_aligned --window 50
  python plot_grounding_sweep.py --in sweep_results_aligned --band ci95
  python plot_grounding_sweep.py --in sweep_results_aligned --formats png pdf
"""

from __future__ import annotations

import argparse
import csv
import math
import warnings
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


KNOWN_ORDER = [
    "Baseline",
    "+G-constraint",
    "+G-prior",
    "+G-pot",
    "+G-full",
    "C1-coupled",
    "+D",
    "+G+D",
]

METRIC_GLOSSARY = [
    {
        "abbreviation": "MSR",
        "name": "Mission Success Rate",
        "definition": "Successful missions divided by all episodes.",
        "unit": "%",
        "preferred_use": "Overall task completion across the full training budget.",
    },
    {
        "abbreviation": "MSR_late",
        "name": "Late-window Mission Success Rate",
        "definition": "Successful missions in the final evaluation window divided by episodes in that window.",
        "unit": "%",
        "preferred_use": "Approximate final learned performance; report the late-window length.",
    },
    {
        "abbreviation": "SMS",
        "name": "Safe Mission Success Rate",
        "definition": "Episodes that both succeed and have zero hazard collisions, divided by all episodes.",
        "unit": "%",
        "preferred_use": "Joint safety and task-completion outcome.",
    },
    {
        "abbreviation": "HCR",
        "name": "Hazard Collisions per Successful Mission",
        "definition": "Total hazard collisions in successful episodes divided by the number of successful episodes.",
        "unit": "collisions / successful mission",
        "preferred_use": "Collision severity among completed missions. This is a conditional mean, not a percentage.",
    },
    {
        "abbreviation": "HCR_pct",
        "name": "Hazard-Collision Incidence among Successful Missions",
        "definition": "Successful episodes with at least one collision divided by all successful episodes.",
        "unit": "%",
        "preferred_use": "Probability that a completed mission contained any collision.",
    },
    {
        "abbreviation": "Coll/ep",
        "name": "Collisions per Episode",
        "definition": "Hazard collisions divided by all episodes, usually inside a rolling window.",
        "unit": "collisions / episode",
        "preferred_use": "Learning-curve diagnostic only; do not label it HCR.",
    },
    {
        "abbreviation": "EQA",
        "name": "Exploration Query Accuracy",
        "definition": "Correct collection decisions during epsilon exploration divided by exploration query attempts.",
        "unit": "%",
        "preferred_use": "Principal Discovery metric because Discovery replaces this branch.",
    },
    {
        "abbreviation": "OCA",
        "name": "Overall Collection Accuracy",
        "definition": "All correct collection attempts divided by all collection attempts, including Q-table exploitation.",
        "unit": "%",
        "preferred_use": "End-to-end collection-policy diagnostic.",
    },
    {
        "abbreviation": "CSR",
        "name": "Collection Success Rate",
        "definition": "Deprecated ambiguous label previously used for either EQA or OCA.",
        "unit": "%",
        "preferred_use": "Do not use without an explicit formula; replace with EQA or OCA.",
    },
    {
        "abbreviation": "ETT_hit",
        "name": "Episodes to Threshold among Hits",
        "definition": "Endpoint episode count of the first rolling window whose MSR reaches the threshold, calculated only for runs that reach it.",
        "unit": "episodes",
        "preferred_use": "Report as mean +/- std together with THR.",
    },
    {
        "abbreviation": "THR",
        "name": "Threshold Hit Rate",
        "definition": "Runs reaching the ETT criterion within the episode budget divided by all runs.",
        "unit": "%",
        "preferred_use": "Must accompany conditional ETT.",
    },
    {
        "abbreviation": "rETT",
        "name": "Restricted Episodes to Threshold",
        "definition": "Mean of ETT for hit runs and the episode budget N for non-hit runs.",
        "unit": "episodes",
        "preferred_use": "Optional single-number all-run comparison that penalises non-hits without pretending their true ETT is known.",
    },
    {
        "abbreviation": "cETT",
        "name": "Legacy Censored Episodes to Threshold",
        "definition": "Mean of ETT for hit runs and N+1 for non-hit runs.",
        "unit": "episodes",
        "preferred_use": "Audit/backward compatibility only; not recommended as the sole reported ETT metric.",
    },
    {
        "abbreviation": "steps_late",
        "name": "Late Successful-Mission Steps",
        "definition": "Mean episode length among successful episodes in the final evaluation window.",
        "unit": "steps",
        "preferred_use": "Path/execution efficiency after learning.",
    },
    {
        "abbreviation": "lang_err",
        "name": "Language Errors",
        "definition": "Episodes with an explicitly incorrect grounding or coupled-parser result.",
        "unit": "episodes",
        "preferred_use": "Audit of language-component failures; interpret with lang_eval_episodes.",
    },
    {
        "abbreviation": "Reward",
        "name": "Episode Return",
        "definition": "Sum of environment rewards over one episode.",
        "unit": "reward units",
        "preferred_use": "Learning diagnostic; not a substitute for task and safety metrics.",
    },
]


def existing_file(directory: Path, preferred: str, alternatives: Iterable[str]) -> Path | None:
    candidates = [directory / preferred] + [directory / name for name in alternatives]
    for path in candidates:
        if path.exists():
            return path
    return None


def ordered_variants(values: Iterable[str]) -> list[str]:
    seen = list(dict.fromkeys(str(v) for v in values))
    return [v for v in KNOWN_ORDER if v in seen] + sorted(v for v in seen if v not in KNOWN_ORDER)


def save_figure(fig: plt.Figure, out_dir: Path, stem: str, formats: list[str], dpi: int) -> None:
    fig.tight_layout()
    for fmt in formats:
        fig.savefig(out_dir / f"{stem}.{fmt}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def write_glossary(out_dir: Path) -> None:
    df = pd.DataFrame(METRIC_GLOSSARY)
    df.to_csv(out_dir / "metric_glossary.csv", index=False)
    lines = [
        "| Abbreviation | Name | Definition | Unit | Preferred use |",
        "|---|---|---|---|---|",
    ]
    for row in METRIC_GLOSSARY:
        vals = [str(row[k]).replace("|", "\\|") for k in
                ("abbreviation", "name", "definition", "unit", "preferred_use")]
        lines.append("| " + " | ".join(vals) + " |")
    (out_dir / "metric_glossary.md").write_text("\n".join(lines) + "\n")


def write_figure_manifest(out_dir: Path) -> None:
    rows = [
        ("summary_msr_overall_late", "Grouped bar", "Overall and final-window mission success", "Primary performance summary"),
        ("summary_sms", "Bar", "Safe mission success", "Primary joint safety-performance result"),
        ("summary_hcr", "Bar", "Collisions per successful mission", "Primary conditional safety result"),
        ("summary_hcr_incidence", "Bar", "Percentage of successful missions with any collision", "Companion safety incidence result"),
        ("summary_eqa_oca", "Grouped bar", "Exploration-only versus overall collection accuracy", "Discovery interpretation"),
        ("summary_steps_late", "Bar", "Late successful-mission length", "Execution efficiency"),
        ("learning_msr", "Line with uncertainty", "Rolling mission success", "Main learning curve"),
        ("learning_sms", "Line with uncertainty", "Rolling safe mission success", "Safety-aware learning curve"),
        ("learning_collisions_per_episode", "Line with uncertainty", "Rolling collisions per episode", "Exposure diagnostic; not HCR"),
        ("learning_hcr", "Line with uncertainty", "Rolling collisions per successful mission", "Conditional safety learning curve"),
        ("learning_hcr_incidence", "Line with uncertainty", "Rolling collision incidence among successful missions", "Conditional safety incidence"),
        ("learning_successful_steps", "Line with uncertainty", "Rolling successful-mission length", "Learning efficiency"),
        ("learning_reward", "Line with uncertainty", "Rolling episode return", "RL diagnostic"),
        ("learning_eqa", "Line with uncertainty", "Rolling exploration query accuracy", "Discovery-specific curve"),
        ("learning_oca", "Line with uncertainty", "Rolling overall collection accuracy", "Collection-policy diagnostic"),
        ("learning_grid_msr_collisions", "Per-variant grid", "MSR and collisions with shared axis scales", "Diagnostic alternative to dual-axis panels"),
        ("distribution_*", "Box plots", "Across-run distributions", "Variability and outlier inspection"),
        ("pareto_hcr_vs_msr_late", "Scatter", "Safety-performance trade-off", "Mechanism comparison"),
        ("pareto_sms_vs_msr_late", "Scatter", "Joint safe success versus learned success", "Mechanism comparison"),
        ("ett_conditional_hits", "Bar", "ETT among runs that reached", "Use only with THR"),
        ("ett_hit_rate", "Bar", "Threshold hit rate", "Mandatory companion to ETT"),
        ("ett_cumulative_attainment", "Step curve", "Fraction of runs reaching threshold by episode", "Best complete ETT visual"),
        ("ett_distribution_hits", "Box plot", "ETT distribution among hits", "Run variability"),
        ("ett_restricted_and_censored", "Grouped bar", "Restricted and legacy censored ETT", "Audit only"),
        ("per_config_msr_late", "Grouped bar", "Late MSR by hazard configuration", "Context-slice convergence"),
        ("per_config_collisions", "Grouped bar", "Late collisions by hazard configuration", "Configuration safety audit"),
    ]
    df = pd.DataFrame(rows, columns=["figure_stem", "type", "shows", "recommended_use"])
    df.to_csv(out_dir / "figure_manifest.csv", index=False)


def band_scale(values: np.ndarray, mode: str) -> np.ndarray:
    """Convert across-run standard deviation into the requested band."""
    n = np.sum(np.isfinite(values), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        sd = np.nanstd(values, axis=0)
    if mode == "std":
        return sd
    if mode == "sem":
        return sd / np.sqrt(np.maximum(n, 1))
    if mode == "ci95":
        return 1.96 * sd / np.sqrt(np.maximum(n, 1))
    return np.zeros_like(sd)


def plot_curve_collection(
    curves: dict[str, tuple[np.ndarray, np.ndarray]],
    variants: list[str],
    title: str,
    ylabel: str,
    out_dir: Path,
    stem: str,
    formats: list[str],
    dpi: int,
    band: str,
    ylim: tuple[float, float] | None = None,
    horizontal: float | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(11, 6.5))
    for variant in variants:
        if variant not in curves:
            continue
        x, matrix = curves[variant]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            mean = np.nanmean(matrix, axis=0)
        spread = band_scale(matrix, band)
        line, = ax.plot(x, mean, linewidth=2.2, label=variant)
        if band != "none":
            ax.fill_between(x, mean - spread, mean + spread,
                            alpha=0.14, color=line.get_color())
    if horizontal is not None:
        ax.axhline(horizontal, linestyle=":", linewidth=1.5)
    ax.set_title(title)
    ax.set_xlabel("Episode")
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(alpha=0.25)
    ax.legend(ncol=2)
    save_figure(fig, out_dir, stem, formats, dpi)


def rolling_ratio(correct: pd.Series, attempts: pd.Series, window: int) -> np.ndarray:
    numerator = correct.rolling(window, min_periods=window).sum()
    denominator = attempts.rolling(window, min_periods=window).sum()
    return (100.0 * numerator / denominator.replace(0, np.nan)).to_numpy()


def build_episode_curves(
    episodes: pd.DataFrame,
    variants: list[str],
    window: int,
) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Return metric -> variant -> (x, matrix[runs, episodes])."""
    aliases = {
        "reward": ["reward", "episode_reward", "return", "episode_return"],
        "eqa_attempts": ["explore_query_attempts", "exploration_query_attempts"],
        "eqa_correct": ["explore_query_correct", "exploration_query_correct"],
        "oca_attempts": ["all_collect_attempts", "collect_attempts"],
        "oca_correct": ["all_collect_correct", "collect_correct"],
    }

    def first_col(names: list[str]) -> str | None:
        return next((name for name in names if name in episodes.columns), None)

    reward_col = first_col(aliases["reward"])
    eqa_att = first_col(aliases["eqa_attempts"])
    eqa_cor = first_col(aliases["eqa_correct"])
    oca_att = first_col(aliases["oca_attempts"])
    oca_cor = first_col(aliases["oca_correct"])

    metrics: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}

    for variant in variants:
        frame_v = episodes[episodes["variant"] == variant]
        run_ids = sorted(frame_v["run"].unique())
        per_metric: dict[str, list[np.ndarray]] = {}

        for run in run_ids:
            frame = frame_v[frame_v["run"] == run].sort_values("episode").copy()
            x = frame["episode"].to_numpy(dtype=int) + 1
            success = frame["success"].astype(float)
            collisions = frame["collisions"].astype(float)
            safe_success = ((success == 1) & (collisions == 0)).astype(float)

            generated = {
                "MSR": 100.0 * success.rolling(window, min_periods=window).mean().to_numpy(),
                "SMS": 100.0 * safe_success.rolling(window, min_periods=window).mean().to_numpy(),
                "coll_ep": collisions.rolling(window, min_periods=window).mean().to_numpy(),
            }

            succ_count = success.rolling(window, min_periods=window).sum()
            coll_success = (collisions * success).rolling(window, min_periods=window).sum()
            any_coll_success = ((success == 1) & (collisions > 0)).astype(float).rolling(
                window, min_periods=window
            ).sum()
            generated["HCR"] = (coll_success / succ_count.replace(0, np.nan)).to_numpy()
            generated["HCR_pct"] = (
                100.0 * any_coll_success / succ_count.replace(0, np.nan)
            ).to_numpy()

            if "steps" in frame.columns:
                successful_steps = frame["steps"].where(success == 1)
                generated["steps_success"] = successful_steps.rolling(
                    window, min_periods=1
                ).mean().to_numpy()

            if reward_col:
                generated["reward"] = frame[reward_col].astype(float).rolling(
                    window, min_periods=window
                ).mean().to_numpy()

            if eqa_att and eqa_cor:
                generated["EQA"] = rolling_ratio(
                    frame[eqa_cor].astype(float),
                    frame[eqa_att].astype(float),
                    window,
                )

            if oca_att and oca_cor:
                generated["OCA"] = rolling_ratio(
                    frame[oca_cor].astype(float),
                    frame[oca_att].astype(float),
                    window,
                )

            if "language_correct" in frame.columns:
                observed = frame["language_correct"].notna().astype(float)
                errors = ((frame["language_correct"] == False) &  # noqa: E712
                          frame["language_correct"].notna()).astype(float)
                generated["lang_error_pct"] = rolling_ratio(errors, observed, window)

            for metric, values in generated.items():
                per_metric.setdefault(metric, []).append(values)

        for metric, arrays in per_metric.items():
            lengths = {len(a) for a in arrays}
            if len(lengths) != 1:
                warnings.warn(f"{variant}/{metric}: unequal run lengths; skipping")
                continue
            metrics.setdefault(metric, {})[variant] = (x, np.vstack(arrays))

    return metrics


def plot_per_variant_grid(
    curves: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    variants: list[str],
    out_dir: Path,
    formats: list[str],
    dpi: int,
    band: str,
) -> None:
    if "MSR" not in curves or "coll_ep" not in curves:
        return

    # Shared collision axis fixes the misleading panel-specific scales.
    all_collision_means = []
    for variant in variants:
        if variant in curves["coll_ep"]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                all_collision_means.append(np.nanmean(curves["coll_ep"][variant][1], axis=0))
    coll_max = max((float(np.nanmax(x)) for x in all_collision_means), default=1.0)
    coll_max = max(0.05, 1.08 * coll_max)

    cols = 3
    rows = int(math.ceil(len(variants) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(17, 5.2 * rows), squeeze=False)
    for ax, variant in zip(axes.flat, variants):
        ax2 = ax.twinx()
        if variant in curves["MSR"]:
            x, matrix = curves["MSR"][variant]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                mean = np.nanmean(matrix, axis=0)
            spread = band_scale(matrix, band)
            line, = ax.plot(x, mean, linewidth=2.1, label="MSR")
            if band != "none":
                ax.fill_between(x, mean - spread, mean + spread,
                                alpha=0.12, color=line.get_color())
        if variant in curves["coll_ep"]:
            x, matrix = curves["coll_ep"][variant]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                mean = np.nanmean(matrix, axis=0)
            spread = band_scale(matrix, band)
            line2, = ax2.plot(x, mean, linestyle="--", linewidth=1.8,
                              label="Collisions/episode")
            if band != "none":
                ax2.fill_between(x, np.maximum(0, mean - spread), mean + spread,
                                 alpha=0.10, color=line2.get_color())
        ax.set_title(variant)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Rolling MSR (%)")
        ax.set_ylim(0, 102)
        ax2.set_ylabel("Rolling collisions/episode")
        ax2.set_ylim(0, coll_max)
        ax.grid(alpha=0.22)
    for ax in axes.flat[len(variants):]:
        ax.axis("off")
    fig.suptitle("Per-variant learning: MSR and collisions (shared axis scales)", y=1.01)
    save_figure(fig, out_dir, "learning_grid_msr_collisions", formats, dpi)


def summary_bar(
    summary: pd.DataFrame,
    variants: list[str],
    metrics: list[tuple[str, str, str | None]],
    title: str,
    out_dir: Path,
    stem: str,
    formats: list[str],
    dpi: int,
) -> None:
    frame = summary.set_index("variant").reindex(variants)
    x = np.arange(len(variants))
    width = 0.8 / max(1, len(metrics))
    fig, ax = plt.subplots(figsize=(12, 6.5))
    for index, (metric, label, std_col) in enumerate(metrics):
        if metric not in frame.columns:
            continue
        offset = (index - (len(metrics) - 1) / 2) * width
        yerr = frame[std_col].to_numpy() if std_col and std_col in frame.columns else None
        ax.bar(x + offset, frame[metric].to_numpy(), width,
               yerr=yerr, capsize=3, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(variants, rotation=18, ha="right")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    if len(metrics) > 1:
        ax.legend()
    save_figure(fig, out_dir, stem, formats, dpi)


def boxplot_metric(
    run_metrics: pd.DataFrame,
    variants: list[str],
    metric: str,
    ylabel: str,
    title: str,
    out_dir: Path,
    stem: str,
    formats: list[str],
    dpi: int,
    hit_only: bool = False,
) -> None:
    if metric not in run_metrics.columns:
        return
    data = []
    labels = []
    for variant in variants:
        subset = run_metrics[run_metrics["variant"] == variant]
        if hit_only and "ETT_hit" in subset:
            subset = subset[subset["ETT_hit"] == 1]
        values = subset[metric].dropna().to_numpy()
        if values.size:
            data.append(values)
            labels.append(variant)
    if not data:
        return
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.boxplot(data, tick_labels=labels, showmeans=True)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=18)
    ax.grid(axis="y", alpha=0.25)
    save_figure(fig, out_dir, stem, formats, dpi)


def recompute_ett(
    episodes: pd.DataFrame,
    episodes_budget: int,
    window: int,
    threshold: float,
) -> pd.DataFrame:
    rows = []
    for (variant, run), frame in episodes.groupby(["variant", "run"], sort=False):
        ordered = frame.sort_values("episode")
        success = ordered["success"].astype(float).to_numpy()
        hit = False
        ett = episodes_budget + 1
        if len(success) >= window:
            rolling = np.convolve(success, np.ones(window) / window, mode="valid")
            positions = np.flatnonzero(rolling >= threshold)
            if positions.size:
                hit = True
                ett = int(positions[0] + window)
        rows.append({"variant": variant, "run": int(run), "ETT_recomputed": ett,
                     "ETT_hit_recomputed": int(hit)})
    return pd.DataFrame(rows)


def ett_analysis(
    run_metrics: pd.DataFrame,
    variants: list[str],
    episodes_budget: int,
    threshold: float,
    window: int,
    out_dir: Path,
    formats: list[str],
    dpi: int,
) -> pd.DataFrame:
    if not {"ETT", "ETT_hit"}.issubset(run_metrics.columns):
        warnings.warn("ETT and ETT_hit are missing; ETT figures skipped")
        return pd.DataFrame()

    records = []
    for variant in variants:
        subset = run_metrics[run_metrics["variant"] == variant]
        hits = subset[subset["ETT_hit"] == 1]["ETT"].astype(float)
        n = len(subset)
        n_hits = len(hits)
        records.append({
            "variant": variant,
            "n_runs": n,
            "n_hits": n_hits,
            "THR": 100.0 * n_hits / max(1, n),
            "ETT_hit_mean": hits.mean() if n_hits else np.nan,
            "ETT_hit_std": hits.std(ddof=0) if n_hits else np.nan,
            "ETT_hit_median": hits.median() if n_hits else np.nan,
            "ETT_hit_min": hits.min() if n_hits else np.nan,
            "ETT_hit_max": hits.max() if n_hits else np.nan,
            "rETT": np.where(subset["ETT_hit"] == 1, subset["ETT"], episodes_budget).mean(),
            "rETT_std": np.where(
                subset["ETT_hit"] == 1, subset["ETT"], episodes_budget
            ).std(ddof=0),
            "cETT": subset["ETT"].mean(),
            "cETT_std": subset["ETT"].std(ddof=0),
            "threshold": threshold,
            "window": window,
            "episode_budget": episodes_budget,
        })
    table = pd.DataFrame(records)
    table.to_csv(out_dir / "ett_summary_revised.csv", index=False)

    # Conditional ETT among hits.
    fig, ax = plt.subplots(figsize=(12, 6.5))
    x = np.arange(len(table))
    bars = ax.bar(x, table["ETT_hit_mean"], yerr=table["ETT_hit_std"],
                  capsize=4)
    for bar, row in zip(bars, table.itertuples()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f" {row.n_hits}/{row.n_runs} hits", ha="center", va="bottom",
                fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(table["variant"], rotation=18, ha="right")
    ax.set_ylabel("Episodes")
    ax.set_title(
        f"ETT among runs reaching rolling-{window} MSR ≥ {100*threshold:.0f}%"
    )
    ax.set_ylim(0, episodes_budget * 1.08)
    ax.grid(axis="y", alpha=0.25)
    save_figure(fig, out_dir, "ett_conditional_hits", formats, dpi)

    # Hit rate.
    fig, ax = plt.subplots(figsize=(12, 6.5))
    bars = ax.bar(x, table["THR"])
    for bar, value in zip(bars, table["THR"]):
        ax.text(bar.get_x() + bar.get_width() / 2, value,
                f" {value:.1f}%", ha="center", va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels(table["variant"], rotation=18, ha="right")
    ax.set_ylabel("Threshold hit rate (%)")
    ax.set_ylim(0, 105)
    ax.set_title(
        f"THR: runs reaching rolling-{window} MSR ≥ {100*threshold:.0f}% "
        f"within {episodes_budget} episodes"
    )
    ax.grid(axis="y", alpha=0.25)
    save_figure(fig, out_dir, "ett_hit_rate", formats, dpi)

    # Cumulative attainment curve.
    fig, ax = plt.subplots(figsize=(11, 6.5))
    time = np.arange(1, episodes_budget + 1)
    for variant in variants:
        subset = run_metrics[run_metrics["variant"] == variant]
        attained = np.asarray([
            np.mean((subset["ETT_hit"] == 1) & (subset["ETT"] <= t))
            for t in time
        ]) * 100.0
        ax.step(time, attained, where="post", linewidth=2.0, label=variant)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Runs that have reached the threshold (%)")
    ax.set_ylim(0, 102)
    ax.set_title(
        f"Cumulative threshold attainment: rolling-{window} MSR ≥ "
        f"{100*threshold:.0f}%"
    )
    ax.grid(alpha=0.25)
    ax.legend(ncol=2)
    save_figure(fig, out_dir, "ett_cumulative_attainment", formats, dpi)

    # Conditional distribution.
    boxplot_metric(
        run_metrics, variants, "ETT", "Episodes",
        "Distribution of ETT among threshold-reaching runs",
        out_dir, "ett_distribution_hits", formats, dpi, hit_only=True,
    )

    # Restricted vs legacy censored means.
    fig, ax = plt.subplots(figsize=(12, 6.5))
    width = 0.36
    ax.bar(x - width / 2, table["rETT"], width, yerr=table["rETT_std"],
           capsize=3, label="rETT: non-hits = N")
    ax.bar(x + width / 2, table["cETT"], width, yerr=table["cETT_std"],
           capsize=3, label="cETT: non-hits = N+1")
    ax.set_xticks(x)
    ax.set_xticklabels(table["variant"], rotation=18, ha="right")
    ax.set_ylabel("Episodes")
    ax.set_title("All-run ETT summaries for audit")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    save_figure(fig, out_dir, "ett_restricted_and_censored", formats, dpi)

    return table


def pareto_scatter(
    run_metrics: pd.DataFrame,
    variants: list[str],
    x_metric: str,
    y_metric: str,
    xlabel: str,
    ylabel: str,
    title: str,
    out_dir: Path,
    stem: str,
    formats: list[str],
    dpi: int,
) -> None:
    if x_metric not in run_metrics or y_metric not in run_metrics:
        return
    fig, ax = plt.subplots(figsize=(9, 7))
    for variant in variants:
        subset = run_metrics[run_metrics["variant"] == variant]
        ax.scatter(subset[x_metric], subset[y_metric], alpha=0.35, s=24)
        ax.scatter([subset[x_metric].mean()], [subset[y_metric].mean()],
                   s=110, marker="X", label=variant)
        ax.annotate(variant, (subset[x_metric].mean(), subset[y_metric].mean()),
                    xytext=(5, 4), textcoords="offset points", fontsize=9)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    save_figure(fig, out_dir, stem, formats, dpi)


def per_config_plots(
    per_config: pd.DataFrame,
    variants: list[str],
    out_dir: Path,
    formats: list[str],
    dpi: int,
) -> None:
    if per_config.empty or "config" not in per_config:
        return
    configs = sorted(per_config["config"].dropna().astype(str).unique())
    x = np.arange(len(variants))
    width = 0.8 / max(1, len(configs))

    for metric, ylabel, title, stem in [
        ("MSR_late", "Late-window MSR (%)", "Late mission success by hazard configuration",
         "per_config_msr_late"),
        ("coll_late", "Collisions per episode", "Late collisions by hazard configuration",
         "per_config_collisions"),
    ]:
        if metric not in per_config:
            continue
        fig, ax = plt.subplots(figsize=(12, 6.5))
        for index, config in enumerate(configs):
            frame = per_config[per_config["config"].astype(str) == config].set_index(
                "variant"
            ).reindex(variants)
            offset = (index - (len(configs) - 1) / 2) * width
            std_col = f"{metric}_std"
            yerr = frame[std_col] if std_col in frame else None
            ax.bar(x + offset, frame[metric], width, yerr=yerr,
                   capsize=3, label=f"Config {config}")
        ax.set_xticks(x)
        ax.set_xticklabels(variants, rotation=18, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
        save_figure(fig, out_dir, stem, formats, dpi)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="input_dir", default="sweep_results_aligned")
    parser.add_argument("--out", default=None)
    parser.add_argument("--window", type=int, default=50)
    parser.add_argument("--late-window", type=int, default=200)
    parser.add_argument("--ett-threshold", type=float, default=0.60)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--band", choices=["std", "sem", "ci95", "none"], default="std")
    parser.add_argument("--formats", nargs="+", choices=["png", "pdf", "svg"],
                        default=["png"])
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--variants", nargs="*", default=None)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    out_dir = Path(args.out) if args.out else input_dir / "figures_comprehensive"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_glossary(out_dir)
    write_figure_manifest(out_dir)

    summary_path = existing_file(
        input_dir, "sweep_summary.csv",
        ["sweep_summary(1).csv"],
    )
    runs_path = existing_file(input_dir, "sweep_run_metrics.csv", [])
    episodes_path = existing_file(input_dir, "sweep_episodes.csv", ["episodes.csv"])
    config_path = existing_file(input_dir, "sweep_per_config.csv", ["per_config.csv"])

    if summary_path is None or runs_path is None:
        raise SystemExit(
            "Required files not found. Need sweep_summary.csv and "
            "sweep_run_metrics.csv in --in."
        )

    summary = pd.read_csv(summary_path)
    run_metrics = pd.read_csv(runs_path)
    episodes = pd.read_csv(episodes_path) if episodes_path else None
    per_config = pd.read_csv(config_path) if config_path else pd.DataFrame()

    all_variants = ordered_variants(summary["variant"])
    variants = args.variants if args.variants else all_variants
    unknown = [v for v in variants if v not in all_variants]
    if unknown:
        raise SystemExit(f"Unknown variants: {unknown}")

    # ------------------------------------------------------------------
    # Publication-oriented aggregate figures
    # ------------------------------------------------------------------
    summary_bar(
        summary, variants,
        [("MSR", "Overall MSR", "MSR_std"),
         ("MSR_late", f"Final-{args.late_window} MSR", "MSR_late_std")],
        "Mission success: overall and late-window",
        out_dir, "summary_msr_overall_late", args.formats, args.dpi,
    )
    summary_bar(
        summary, variants,
        [("SMS", "SMS", "SMS_std")],
        "Safe Mission Success Rate",
        out_dir, "summary_sms", args.formats, args.dpi,
    )
    summary_bar(
        summary, variants,
        [("HCR", "HCR", "HCR_std")],
        "Hazard collisions per successful mission",
        out_dir, "summary_hcr", args.formats, args.dpi,
    )
    summary_bar(
        summary, variants,
        [("HCR_pct", "HCR incidence", "HCR_pct_std")],
        "Successful missions containing at least one collision",
        out_dir, "summary_hcr_incidence", args.formats, args.dpi,
    )
    summary_bar(
        summary, variants,
        [("EQA", "EQA", "EQA_std"),
         ("OCA", "OCA", "OCA_std")],
        "Collection decision accuracy",
        out_dir, "summary_eqa_oca", args.formats, args.dpi,
    )
    summary_bar(
        summary, variants,
        [("steps_late", "Successful-mission steps", "steps_late_std")],
        f"Execution efficiency in the final {args.late_window} episodes",
        out_dir, "summary_steps_late", args.formats, args.dpi,
    )

    # ------------------------------------------------------------------
    # Per-run distributions and trade-off figures
    # ------------------------------------------------------------------
    for metric, ylabel, title, stem in [
        ("MSR", "MSR (%)", "Distribution of overall mission success", "distribution_msr"),
        ("MSR_late", "Late MSR (%)", "Distribution of late mission success",
         "distribution_msr_late"),
        ("SMS", "SMS (%)", "Distribution of safe mission success", "distribution_sms"),
        ("HCR", "Collisions / successful mission",
         "Distribution of hazard collisions among successful missions",
         "distribution_hcr"),
        ("HCR_pct", "Successful missions with collisions (%)",
         "Distribution of collision incidence", "distribution_hcr_incidence"),
        ("steps_late", "Steps", "Distribution of late successful-mission steps",
         "distribution_steps_late"),
        ("EQA", "EQA (%)", "Distribution of exploration query accuracy",
         "distribution_eqa"),
        ("OCA", "OCA (%)", "Distribution of overall collection accuracy",
         "distribution_oca"),
    ]:
        boxplot_metric(run_metrics, variants, metric, ylabel, title,
                       out_dir, stem, args.formats, args.dpi)

    pareto_scatter(
        run_metrics, variants, "HCR", "MSR_late",
        "Hazard collisions per successful mission",
        "Late mission success (%)",
        "Safety–performance trade-off across independent runs",
        out_dir, "pareto_hcr_vs_msr_late", args.formats, args.dpi,
    )
    pareto_scatter(
        run_metrics, variants, "SMS", "MSR_late",
        "Safe mission success (%)",
        "Late mission success (%)",
        "Joint safety and learned performance",
        out_dir, "pareto_sms_vs_msr_late", args.formats, args.dpi,
    )

    # ------------------------------------------------------------------
    # ETT: recompute/audit when episode logs exist, then plot clearly.
    # ------------------------------------------------------------------
    if episodes is not None:
        audit = recompute_ett(
            episodes, args.episodes, args.window, args.ett_threshold
        )
        audit = run_metrics.merge(audit, on=["variant", "run"], how="left")
        audit["ETT_match"] = (
            (audit["ETT"].astype(int) == audit["ETT_recomputed"].astype(int)) &
            (audit["ETT_hit"].astype(int) == audit["ETT_hit_recomputed"].astype(int))
        )
        audit.to_csv(out_dir / "ett_audit.csv", index=False)
        mismatches = int((~audit["ETT_match"]).sum())
        if mismatches:
            warnings.warn(
                f"{mismatches} stored ETT rows disagree with recomputation. "
                "The plots use recomputed values."
            )
            run_metrics = run_metrics.drop(columns=["ETT", "ETT_hit"]).merge(
                audit[["variant", "run", "ETT_recomputed", "ETT_hit_recomputed"]],
                on=["variant", "run"], how="left",
            ).rename(columns={
                "ETT_recomputed": "ETT",
                "ETT_hit_recomputed": "ETT_hit",
            })

    ett_analysis(
        run_metrics, variants, args.episodes, args.ett_threshold, args.window,
        out_dir, args.formats, args.dpi,
    )

    # ------------------------------------------------------------------
    # Learning curves from raw episode logs.
    # ------------------------------------------------------------------
    if episodes is not None:
        curves = build_episode_curves(episodes, variants, args.window)
        curve_specs = [
            ("MSR", f"Rolling mission success (window {args.window})",
             "Mission success rate (%)", "learning_msr", (0, 102), 100*args.ett_threshold),
            ("SMS", f"Rolling safe mission success (window {args.window})",
             "Safe mission success rate (%)", "learning_sms", (0, 102), None),
            ("coll_ep", f"Rolling collisions per episode (window {args.window})",
             "Collisions per episode", "learning_collisions_per_episode", None, None),
            ("HCR", f"Rolling HCR among successful missions (window {args.window})",
             "Collisions per successful mission", "learning_hcr", None, None),
            ("HCR_pct", f"Rolling collision incidence among successes (window {args.window})",
             "Successful missions with collision (%)", "learning_hcr_incidence",
             (0, 102), None),
            ("steps_success", f"Rolling successful-mission length (window {args.window})",
             "Steps", "learning_successful_steps", None, None),
            ("reward", f"Rolling episode return (window {args.window})",
             "Episode return", "learning_reward", None, None),
            ("EQA", f"Rolling exploration query accuracy (window {args.window})",
             "EQA (%)", "learning_eqa", (0, 102), None),
            ("OCA", f"Rolling overall collection accuracy (window {args.window})",
             "OCA (%)", "learning_oca", (0, 102), None),
            ("lang_error_pct", f"Rolling language-error incidence (window {args.window})",
             "Language errors (%)", "learning_language_errors", (0, 102), None),
        ]
        for key, title, ylabel, stem, ylim, horizontal in curve_specs:
            if key in curves:
                plot_curve_collection(
                    curves[key], variants, title, ylabel, out_dir, stem,
                    args.formats, args.dpi, args.band, ylim, horizontal,
                )
        plot_per_variant_grid(
            curves, variants, out_dir, args.formats, args.dpi, args.band
        )
    else:
        warnings.warn(
            "sweep_episodes.csv not found: learning curves and ETT "
            "recomputation were skipped."
        )

    per_config_plots(per_config, variants, out_dir, args.formats, args.dpi)

    print(f"\nGenerated figures and tables in: {out_dir}")
    print("Key publication candidates:")
    print("  learning_msr")
    print("  learning_sms")
    print("  learning_hcr")
    print("  summary_msr_overall_late")
    print("  summary_sms")
    print("  summary_hcr")
    print("  ett_conditional_hits")
    print("  ett_hit_rate")
    print("  ett_cumulative_attainment")
    print("\nETT rule:")
    print(
        f"  first endpoint of a rolling-{args.window} window with "
        f"MSR >= {100*args.ett_threshold:.0f}%"
    )
    print("  report ETT_hit among reaching runs together with THR")
    print("  rETT and cETT are audit/secondary summaries")


if __name__ == "__main__":
    main()
