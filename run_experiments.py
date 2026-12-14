"""Run a reproducible synthetic benchmark for lightweight change detectors."""
from __future__ import annotations
import argparse
import json
import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from change_detection import make_case, DETECTORS, run_detector, event_metrics

CASES = ["stable_mean_shift", "increasing_noise", "gradual_drift",
         "isolated_spikes", "noise_then_shift"]


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--length", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--matching-window", type=int, default=120)
    args = parser.parse_args()
    if args.repeats < 1 or args.length < 300:
        parser.error("--repeats must be >=1 and --length must be >=300")
    outdir = "outputs"
    figdir = os.path.join(outdir, "figures")
    ensure_dir(figdir)
    rows = []
    examples = {}
    start_all = time.perf_counter()

    for ci, case_name in enumerate(CASES):
        for rep in range(args.repeats):
            case_seed = args.seed + ci*100_000 + rep
            case = make_case(case_name, length=args.length, seed=case_seed)
            for det_name, det_fn in DETECTORS.items():
                flags, elapsed = run_detector(det_fn, case.x)
                metrics = event_metrics(flags, case.change_points, len(case.x),
                                        matching_window=args.matching_window)
                rows.append({
                    "case": case_name, "repeat": rep, "seed": case_seed,
                    "detector": det_name, "runtime_seconds": elapsed,
                    **metrics
                })
                if rep == 0:
                    examples[(case_name, det_name)] = (case, flags)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outdir, "scenario_metrics.csv"), index=False)

    summary = (df.groupby(["case", "detector"], dropna=False)
                 .agg(event_recall=("event_recall", "mean"),
                      missed_events=("missed_events", "mean"),
                      false_alarms_per_1000_stable_samples=("false_alarms_per_1000_stable_samples", "mean"),
                      post_change_unmatched_episodes=("post_change_unmatched_episodes", "mean"),
                      median_detection_delay=("median_detection_delay", "median"),
                      runtime_ms=("runtime_seconds", lambda s: 1000*s.mean()),
                      runtime_sd_ms=("runtime_seconds", lambda s: 1000*s.std(ddof=1)))
                 .reset_index())
    summary.to_csv(os.path.join(outdir, "summary_metrics.csv"), index=False)

    # Paired comparisons by case/repeat; useful for bootstrap or paired tests later.
    pivot = df.pivot_table(index=["case", "repeat"], columns="detector",
                           values=["event_recall", "false_alarms_per_1000",
                                   "median_detection_delay", "runtime_seconds"])
    comp_rows = []
    for case in CASES:
        for metric in ["event_recall", "false_alarms_per_1000",
                       "post_change_unmatched_episodes", "median_detection_delay",
                       "runtime_seconds"]:
            try:
                a = pivot.loc[case, (metric, "AdaptiveRobust")]
                for baseline in ["RollingRobustZ", "CUSUM", "EWMA", "PageHinkley"]:
                    b = pivot.loc[case, (metric, baseline)]
                    diff = (a-b).dropna()
                    comp_rows.append({
                        "case": case, "metric": metric, "candidate": "AdaptiveRobust",
                        "baseline": baseline, "mean_paired_difference": float(diff.mean()) if len(diff) else np.nan,
                        "n_paired": int(len(diff))
                    })
            except KeyError:
                pass
    pd.DataFrame(comp_rows).to_csv(os.path.join(outdir, "paired_comparisons.csv"), index=False)

    # Example traces: candidate and baselines on the same first repeat.
    for case_name in CASES:
        case = make_case(case_name, length=args.length, seed=args.seed + CASES.index(case_name)*100_000)
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(case.x, linewidth=0.8, label="Signal")
        for cp in case.change_points:
            ax.axvline(cp, linestyle="--", linewidth=1, label=f"True onset {cp}")
        ax.set_title(f"Signal scenario: {case_name}")
        ax.set_xlabel("Sample")
        ax.set_ylabel("Value")
        ax.legend(loc="upper left", ncol=3)
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, f"signal_{case_name}.png"), dpi=160)
        plt.close(fig)

        fig, axes = plt.subplots(len(DETECTORS), 1, figsize=(12, 2.2*len(DETECTORS)), sharex=True)
        for ax, det_name in zip(axes, DETECTORS):
            _, flags = examples[(case_name, det_name)]
            ax.plot(case.x, linewidth=0.7, label="Signal")
            alarm_idx = np.flatnonzero(flags)
            if len(alarm_idx):
                ax.scatter(alarm_idx, case.x[alarm_idx], s=10, marker="x", label="Alarm")
            for cp in case.change_points:
                ax.axvline(cp, linestyle="--", linewidth=0.8)
            ax.set_ylabel(det_name)
        axes[-1].set_xlabel("Sample")
        fig.suptitle(f"Detector alarms: {case_name}", y=1.0)
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, f"alarms_{case_name}.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

    # Summary figures across all scenarios
    for metric, ylabel in [
        ("event_recall", "Mean event recall"),
        ("false_alarms_per_1000_stable_samples", "False alarms per 1,000 stable pre-change samples"),
        ("runtime_ms", "Mean runtime (ms)")
    ]:
        pivot_sum = summary.pivot(index="case", columns="detector", values=metric)
        ax = pivot_sum.plot(kind="bar", figsize=(12, 5))
        ax.set_ylabel(ylabel)
        ax.set_title(f"Detector comparison: {ylabel}")
        ax.tick_params(axis="x", rotation=25)
        plt.tight_layout()
        plt.savefig(os.path.join(figdir, f"summary_{metric}.png"), dpi=160)
        plt.close()

    metadata = {
        "seed": args.seed, "repeats": args.repeats, "length": args.length,
        "matching_window": args.matching_window, "cases": CASES,
        "detectors": list(DETECTORS.keys()),
        "elapsed_seconds": time.perf_counter()-start_all,
        "note": "Candidate detector is exploratory; novelty and superiority are not established."
    }
    with open(os.path.join(outdir, "run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print("Experiment complete.")
    print(f"Outputs saved under: {os.path.abspath(outdir)}")
    print("\nSummary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
