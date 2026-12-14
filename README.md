# Adaptive Change-Point Detection: Starter Research Project

This is a CPU-only Python starter project for investigating adaptive change-point detection under changing noise and drift. It runs on Windows with Python 3.10+.

## Important research note

The included `AdaptiveRobustDetector` is a **candidate method to investigate**, not a validated novel contribution. Its components (rolling robust scale estimation, adaptive thresholds, and persistence) have precedents in the literature. Before claiming novelty, conduct a focused literature review and demonstrate exactly what is different. Do not describe the method as novel unless the review and experiments support that claim.

## 1. Setup on Windows

1. Install Python 3.10 or newer from https://www.python.org/downloads/ and enable **Add Python to PATH**.
2. Extract this ZIP to a folder such as `C:\research\adaptive_change_detection`.
3. Open that folder in VS Code, or open Command Prompt in the folder.
4. Create a virtual environment:

   ```bat
   py -m venv .venv
   .venv\Scripts\activate
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

## 2. Run the complete synthetic benchmark

```bat
python run_experiments.py
```

This generates:
- `outputs/scenario_metrics.csv` — per-run metrics for all detectors
- `outputs/summary_metrics.csv` — aggregate metrics
- `outputs/paired_comparisons.csv` — paired comparisons of candidate method vs baselines
- `outputs/parameter_sensitivity.csv` — small sensitivity analysis
- `outputs/figures/` — example traces and summary plots
- `outputs/run_metadata.json` — settings and random seed

The default run is intentionally modest and should run on a normal laptop. Increase `--repeats` after checking the first run.

## 3. Useful commands

Run a smaller smoke test:
```bat
python run_experiments.py --repeats 3 --length 800
```

Run a larger benchmark:
```bat
python run_experiments.py --repeats 30 --length 2000
```

Change the random seed:
```bat
python run_experiments.py --seed 123
```

## 4. Experimental design

Synthetic scenarios include:
- abrupt mean shift under stable noise
- abrupt shift while noise increases
- gradual drift
- isolated outlier spikes
- a shift after a period of elevated noise

The detector comparison includes:
- rolling robust z-score (simple baseline)
- CUSUM
- EWMA
- Page-Hinkley
- candidate adaptive robust detector

Metrics include event-level detection rate, false alarms per 1,000 samples, median detection delay, and runtime. These metrics are descriptive and depend on the defined event matching rule. Inspect the trace plots and missed/false alarms, not only the aggregate score.

## 5. What to do before writing a paper

1. Read primary papers on CUSUM, EWMA, Page-Hinkley, robust online change detection, and adaptive thresholds.
2. Freeze the evaluation protocol before tuning the candidate method.
3. Tune all baselines fairly, using the same training/calibration segments or a clearly stated validation protocol.
4. Run repeated trials and report uncertainty (e.g., bootstrap confidence intervals).
5. Add at least one real dataset with documented change points if a suitable dataset is available. Do not label synthetic results as real-world validation.
6. Run ablations: disable scale adaptation, disable persistence, and compare robust vs non-robust scale.
7. Report negative results and limitations. Do not claim superiority if results do not support it.
8. Check the target journal's current indexing and scope before submission.

## 6. Output interpretation

- Consecutive flagged samples are grouped into alarm episodes (default: detections separated by at most 2 unflagged samples are merged).
- An episode is matched to a true change if the episode onset falls between the true change point and `true_change + matching_window`.
- Episodes beginning before a true event or beyond the matching window count as false alarms. This episode-level metric is more suitable than counting every flagged sample as a separate false alarm, but the merge gap and matching window should be justified and tested for sensitivity.
- The synthetic generator's known change points make event-level evaluation possible. Gradual drift has a defined onset point, but alternative onset definitions should be tested as a sensitivity analysis.
- Runtime comparisons can be noisy on shared machines. Repeat them and avoid over-interpreting tiny differences.

## Files

- `change_detection.py`: signal generators, detectors, and evaluation metrics
- `run_experiments.py`: benchmark runner, plots, summary tables, paired comparisons
- `sensitivity.py`: optional parameter sensitivity runner
