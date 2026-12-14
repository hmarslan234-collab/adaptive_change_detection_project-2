# Revised change-point evaluation scripts

These two files replace the same-named files in the Version 2 project:
- `change_detection.py`
- `run_experiments.py`

## What changed

1. Each alarm episode can match at most one true change point, and each change point can be matched at most once.
2. Unmatched alarms before the first true change are counted as false-alarm episodes.
3. Unmatched episodes after the first true change are reported separately as `post_change_unmatched_episodes`. These can include redundant alerts or alerts related to later changes; they are not silently counted as false alarms.
4. False-alarm rate is normalized by stable pre-change exposure and explicitly named `false_alarms_per_1000_stable_samples`.
5. The old `false_alarms_per_1000` field remains in the scenario CSV as a compatibility alias, but now has the revised denominator. Do not compare this revised field directly with results from the old script without noting the metric change.

## Important methodological note

This is a transparent evaluation convention, not the only possible definition of false alarms. Because post-change unmatched episodes are separated from pre-change false alarms, report both measures. For a final paper, justify the convention, tune all detectors fairly on validation data, and evaluate on independent test seeds.

## Installation and run (Windows PowerShell)

Activate the project's virtual environment and ensure its requirements are installed. Copy both revised `.py` files into the project folder, replacing the originals after keeping a backup. From that folder run:

```powershell
python run_experiments.py --repeats 30 --length 1200 --seed 2026
```

The script writes new files to `outputs`. Back up or rename the old `outputs` folder first if you want to preserve the original results.

The output summary now includes:
- `event_recall`
- `missed_events`
- `false_alarms_per_1000_stable_samples`
- `post_change_unmatched_episodes`
- `median_detection_delay`
- `runtime_ms` and `runtime_sd_ms`

`noise_then_shift` has two target changes. Inspect its per-repeat rows and example alarm plots, and do not rely on the aggregate recall alone.
