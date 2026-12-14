"""Small parameter sensitivity experiment for the candidate detector."""
import os
import numpy as np
import pandas as pd
from change_detection import make_case, adaptive_robust_detector, event_metrics

def main():
    os.makedirs("outputs", exist_ok=True)
    lengths = 1200
    repeats = 10
    rows = []
    windows = [25, 40, 50, 75, 100]
    thresholds = [3.0, 3.5, 4.0, 4.5, 5.0]
    persistence_values = [1, 2, 3]
    for case_name in ["stable_mean_shift", "increasing_noise", "gradual_drift", "isolated_spikes"]:
        for window in windows:
            for threshold in thresholds:
                for persistence in persistence_values:
                    for rep in range(repeats):
                        case = make_case(case_name, length=lengths,
                                         seed=9000 + rep + window*17 + int(threshold*100))
                        flags = adaptive_robust_detector(
                            case.x, window=window, base_threshold=threshold,
                            persistence=persistence
                        )
                        metrics = event_metrics(flags, case.change_points, len(case.x), 120)
                        rows.append({
                            "case": case_name, "window": window, "threshold": threshold,
                            "persistence": persistence, "repeat": rep, **metrics
                        })
    df = pd.DataFrame(rows)
    path = "outputs/parameter_sensitivity.csv"
    df.to_csv(path, index=False)
    summary = (df.groupby(["case", "window", "threshold", "persistence"], dropna=False)
                 .agg(event_recall=("event_recall", "mean"),
                      false_alarms_per_1000=("false_alarms_per_1000", "mean"),
                      median_delay=("median_detection_delay", "median"))
                 .reset_index())
    summary.to_csv("outputs/parameter_sensitivity_summary.csv", index=False)
    print(f"Saved {path} and outputs/parameter_sensitivity_summary.csv")

if __name__ == "__main__":
    main()
