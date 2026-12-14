"""Signal generation, online detectors, and event-level evaluation.

All algorithms are lightweight and CPU-only. The adaptive detector is a candidate
baseline for research, not a claim of established novelty.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import time
import numpy as np


@dataclass
class SignalCase:
    name: str
    x: np.ndarray
    change_points: list[int]
    description: str


def _noise(rng: np.random.Generator, n: int, sigma: float) -> np.ndarray:
    return rng.normal(0.0, sigma, n)


def make_case(name: str, length: int = 1200, seed: int = 0) -> SignalCase:
    """Create one reproducible signal case with known change onset(s)."""
    rng = np.random.default_rng(seed)
    x = np.zeros(length, dtype=float)
    cp = int(length * 0.5)
    if name == "stable_mean_shift":
        x[:] = _noise(rng, length, 1.0)
        x[cp:] += 1.5
        points = [cp]
        desc = "Abrupt positive mean shift under stable Gaussian noise."
    elif name == "increasing_noise":
        x[:cp] = _noise(rng, cp, 0.7)
        x[cp:] = _noise(rng, length-cp, 1.8)
        x[cp:] += 1.2
        points = [cp]
        desc = "Mean shift coincides with an increase in noise variance."
    elif name == "gradual_drift":
        x[:] = _noise(rng, length, 0.8)
        ramp = max(30, length // 8)
        end = min(length, cp + ramp)
        x[cp:end] += np.linspace(0.0, 1.8, end-cp, endpoint=True)
        if end < length:
            x[end:] += 1.8
        points = [cp]
        desc = "A gradual positive drift begins at the marked onset."
    elif name == "isolated_spikes":
        x[:] = _noise(rng, length, 1.0)
        count = max(5, length // 100)
        idx = rng.choice(np.arange(20, length-20), size=count, replace=False)
        x[idx] += rng.choice([-1, 1], size=count) * rng.uniform(5, 8, size=count)
        points = []
        desc = "Stable process with isolated outlier spikes and no sustained change."
    elif name == "noise_then_shift":
        split = int(length * 0.35)
        x[:split] = _noise(rng, split, 0.7)
        x[split:cp] = _noise(rng, cp-split, 1.8)
        x[cp:] = _noise(rng, length-cp, 1.8) + 1.5
        points = [split, cp]
        desc = "Noise variance increases first, then a mean shift occurs."
    else:
        raise ValueError(f"Unknown case: {name}")
    return SignalCase(name, x, points, desc)


def rolling_robust_z(x: np.ndarray, window: int = 40, threshold: float = 4.0,
                     persistence: int = 1) -> np.ndarray:
    """Rolling median/MAD score baseline; robust to isolated outliers in reference window."""
    x = np.asarray(x, dtype=float)
    flags = np.zeros(len(x), dtype=bool)
    for t in range(window, len(x)):
        ref = x[max(0, t-window):t]
        med = np.median(ref)
        mad = np.median(np.abs(ref - med))
        scale = max(1.4826 * mad, 1e-6)
        flags[t] = abs(x[t] - med) > threshold * scale
    return _enforce_persistence(flags, persistence)


def cusum_detector(x: np.ndarray, warmup: int = 40, k: float = 0.25,
                   h: float = 8.0) -> np.ndarray:
    """Two-sided CUSUM with mean/scale estimated from the warm-up prefix."""
    x = np.asarray(x, dtype=float)
    warmup = min(max(10, warmup), max(10, len(x)//3))
    ref = x[:warmup]
    mu = float(np.mean(ref))
    sigma = max(float(np.std(ref, ddof=1)), 1e-6)
    z = (x - mu) / sigma
    pos = neg = 0.0
    flags = np.zeros(len(x), dtype=bool)
    for t in range(warmup, len(x)):
        pos = max(0.0, pos + z[t] - k)
        neg = min(0.0, neg + z[t] + k)
        if pos > h or neg < -h:
            flags[t] = True
            pos = neg = 0.0
    return flags


def ewma_detector(x: np.ndarray, warmup: int = 40, alpha: float = 0.15,
                  threshold: float = 3.0) -> np.ndarray:
    """EWMA chart with approximate steady-state standardization."""
    x = np.asarray(x, dtype=float)
    warmup = min(max(10, warmup), max(10, len(x)//3))
    ref = x[:warmup]
    mu = float(np.mean(ref))
    sigma = max(float(np.std(ref, ddof=1)), 1e-6)
    z = (x - mu) / sigma
    s = 0.0
    flags = np.zeros(len(x), dtype=bool)
    denom = np.sqrt(alpha / (2.0-alpha))
    for t in range(warmup, len(x)):
        s = alpha*z[t] + (1-alpha)*s
        flags[t] = abs(s) > threshold*denom
    return flags


def page_hinkley_detector(x: np.ndarray, warmup: int = 40, delta: float = 0.005,
                          threshold: float = 8.0) -> np.ndarray:
    """Simple two-sided Page-Hinkley-style mean-shift detector."""
    x = np.asarray(x, dtype=float)
    warmup = min(max(10, warmup), max(10, len(x)//3))
    mu = float(np.mean(x[:warmup]))
    sigma = max(float(np.std(x[:warmup], ddof=1)), 1e-6)
    z = (x-mu)/sigma
    running_mean = 0.0
    cum_pos = cum_neg = min_pos = max_neg = 0.0
    flags = np.zeros(len(x), dtype=bool)
    for t in range(warmup, len(x)):
        running_mean += (z[t] - running_mean) / (t-warmup+1)
        diff = z[t] - running_mean - delta
        cum_pos += diff
        cum_neg += diff
        min_pos = min(min_pos, cum_pos)
        max_neg = max(max_neg, cum_neg)
        if (cum_pos-min_pos > threshold) or (max_neg-cum_neg > threshold):
            flags[t] = True
            cum_pos = cum_neg = min_pos = max_neg = 0.0
            running_mean = 0.0
    return flags


def adaptive_robust_detector(x: np.ndarray, window: int = 50, base_threshold: float = 3.5,
                             adapt_rate: float = 0.02, persistence: int = 2,
                             scale_floor: float = 1e-3) -> np.ndarray:
    """Candidate two-window robust detector with a slowly adapting threshold.

    Compares the median of a recent window with the median of the immediately
    preceding reference window. Scale is estimated robustly from the reference
    window. This reduces immediate contamination of the reference by a sustained
    shift compared with a single rolling point-vs-window score.

    The threshold adapts to the observed alarm frequency. This is an exploratory
    candidate and must be tuned fairly and checked against the literature before
    any novelty claim. No future samples are used.
    """
    x = np.asarray(x, dtype=float)
    flags = np.zeros(len(x), dtype=bool)
    threshold = float(base_threshold)
    exceedance_ema = 0.0
    target_rate = 0.02
    for t in range(2*window, len(x)):
        reference = x[t-2*window:t-window]
        recent = x[t-window:t]
        ref_med = float(np.median(reference))
        recent_med = float(np.median(recent))
        mad = float(np.median(np.abs(reference-ref_med)))
        scale = max(1.4826*mad, scale_floor)
        # Standard error of the difference between robust window medians is
        # approximated by scale * sqrt(2/window); the floor avoids instability.
        denom = max(scale*np.sqrt(2.0/window), scale_floor)
        score = abs(recent_med-ref_med)/denom
        flags[t] = score > threshold
        exceedance_ema = (1-adapt_rate)*exceedance_ema + adapt_rate*float(flags[t])
        threshold += adapt_rate*(exceedance_ema-target_rate)
        threshold = float(np.clip(threshold, 2.0, 8.0))
    return _enforce_persistence(flags, persistence)


def _enforce_persistence(flags: np.ndarray, persistence: int) -> np.ndarray:
    if persistence <= 1:
        return flags.copy()
    out = np.zeros_like(flags, dtype=bool)
    run = 0
    for i, flag in enumerate(flags):
        run = run + 1 if flag else 0
        if run >= persistence:
            out[i-persistence+1:i+1] = True
    return out


DETECTORS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "RollingRobustZ": rolling_robust_z,
    "CUSUM": cusum_detector,
    "EWMA": ewma_detector,
    "PageHinkley": page_hinkley_detector,
    "AdaptiveRobust": adaptive_robust_detector,
}


def event_metrics(flags: np.ndarray, change_points: list[int], length: int,
                  matching_window: int = 100, merge_gap: int = 2) -> dict[str, float]:
    """Evaluate alarm episodes while separating false alarms from repeat alerts.

    Alarm samples separated by at most ``merge_gap`` unflagged samples are merged.
    Each episode can match at most one true change, and each true change can be
    matched at most once. An episode matches a change when its onset lies in
    [change_point, change_point + matching_window].

    Unmatched episodes before the first true change (or anywhere in a no-change
    scenario) are counted as false alarms. Unmatched episodes after the first
    true change are reported separately as post-change unmatched episodes. This
    is a transparent offline benchmark convention, not a universal definition:
    post-change episodes can include redundant alerts or detections of later
    changes, so both event recall and these counts should be reported.
    """
    idx = np.flatnonzero(np.asarray(flags, dtype=bool))
    episodes: list[tuple[int, int]] = []
    if len(idx):
        first = previous = int(idx[0])
        for raw_t in idx[1:]:
            t = int(raw_t)
            if t - previous <= merge_gap + 1:
                previous = t
            else:
                episodes.append((first, previous))
                first = previous = t
        episodes.append((first, previous))

    points = sorted(int(cp) for cp in change_points)
    remaining = set(range(len(episodes)))
    delays: list[int] = []
    matched = 0

    # Match chronologically; an episode and a true change can each be used once.
    for cp in points:
        candidates = sorted(
            (i for i in remaining
             if cp <= episodes[i][0] <= min(length - 1, cp + matching_window)),
            key=lambda i: episodes[i][0]
        )
        if candidates:
            chosen = candidates[0]
            matched += 1
            delays.append(episodes[chosen][0] - cp)
            remaining.remove(chosen)

    if points:
        first_change = points[0]
        false_episode_ids = {
            i for i in remaining if episodes[i][0] < first_change
        }
        post_change_ids = remaining - false_episode_ids
        stable_exposure = max(1, first_change)
    else:
        false_episode_ids = set(remaining)
        post_change_ids = set()
        stable_exposure = max(1, length)

    false_episodes = len(false_episode_ids)
    post_change_unmatched = len(post_change_ids)
    missed = len(points) - matched

    return {
        "event_recall": matched / len(points) if points else float("nan"),
        "missed_events": missed,
        "false_alarms": false_episodes,
        "false_alarm_exposure_samples": stable_exposure,
        "false_alarms_per_1000_stable_samples": false_episodes * 1000 / stable_exposure,
        # Compatibility alias; now normalized by stable pre-change exposure,
        # not by the full signal length as in the previous version.
        "false_alarms_per_1000": false_episodes * 1000 / stable_exposure,
        "post_change_unmatched_episodes": post_change_unmatched,
        "median_detection_delay": float(np.median(delays)) if delays else float("nan"),
        "mean_detection_delay": float(np.mean(delays)) if delays else float("nan"),
        "detections": len(episodes),
        "matched_events": matched,
        "raw_alarm_samples": int(len(idx)),
    }


def run_detector(detector: Callable[[np.ndarray], np.ndarray], x: np.ndarray):
    start = time.perf_counter()
    flags = detector(x)
    elapsed = time.perf_counter()-start
    return flags, elapsed
