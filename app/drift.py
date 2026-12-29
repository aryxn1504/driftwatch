"""Statistical drift detection: PSI, Kolmogorov-Smirnov 2-sample test, and Jensen-Shannon divergence."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp

from .config import JS_WARN, KS_ALPHA, PSI_CRIT, PSI_WARN

EPS = 1e-6


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index (PSI): <0.10 stable, 0.10–0.25 moderate, >=0.25 severe drift."""
    if len(reference) < 10 or len(current) < 10:
        return 0.0
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(reference, quantiles))
    if len(edges) < 3:
        edges = np.linspace(float(reference.min()), float(reference.max()) + EPS, bins + 1)
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)

    ref_pct = np.clip(ref_counts / max(ref_counts.sum(), 1), EPS, 1.0)
    cur_pct = np.clip(cur_counts / max(cur_counts.sum(), 1), EPS, 1.0)
    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(round(max(0.0, psi), 4))


def compute_ks(reference: np.ndarray, current: np.ndarray) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov test returning (ks_stat, p_value)."""
    if len(reference) < 5 or len(current) < 5:
        return 0.0, 1.0
    res = ks_2samp(reference, current)
    return float(round(res.statistic, 4)), float(res.pvalue)


def compute_js_divergence(reference: np.ndarray, current: np.ndarray, bins: int = 12) -> float:
    """Jensen-Shannon divergence bounded in [0, 1] (base 2)."""
    if len(reference) < 10 or len(current) < 10:
        return 0.0
    lo = float(min(reference.min(), current.min()))
    hi = float(max(reference.max(), current.max())) + EPS
    edges = np.linspace(lo, hi, bins + 1)
    ref_h, _ = np.histogram(reference, bins=edges)
    cur_h, _ = np.histogram(current, bins=edges)
    p = np.clip(ref_h / max(ref_h.sum(), 1), EPS, 1.0)
    q = np.clip(cur_h / max(cur_h.sum(), 1), EPS, 1.0)
    p = p / p.sum()
    q = q / q.sum()
    js_dist = float(jensenshannon(p, q, base=2))
    return float(round(js_dist ** 2, 4))  # divergence = distance^2


def histogram_pair(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> dict[str, Any]:
    lo = float(min(reference.min(), current.min()))
    hi = float(max(reference.max(), current.max())) + EPS
    edges = np.linspace(lo, hi, bins + 1)
    ref_h, _ = np.histogram(reference, bins=edges)
    cur_h, _ = np.histogram(current, bins=edges)
    return {
        "labels": [f"{edges[i]:.2f}" for i in range(bins)],
        "reference": [round(float(x / max(ref_h.sum(), 1)), 4) for x in ref_h],
        "current": [round(float(x / max(cur_h.sum(), 1)), 4) for x in cur_h],
    }


@dataclass
class FeatureDrift:
    feature: str
    psi: float
    ks_stat: float
    ks_pvalue: float
    js_divergence: float
    ref_mean: float
    cur_mean: float
    status: str  # "stable" | "moderate" | "severe"
    histogram: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_dataset_drift(
    ref_matrix: np.ndarray,
    cur_matrix: np.ndarray,
    feature_names: list[str],
    ref_probs: np.ndarray | None = None,
    cur_probs: np.ndarray | None = None,
) -> dict[str, Any]:
    features: list[FeatureDrift] = []
    severe_count = 0
    moderate_count = 0

    for idx, fname in enumerate(feature_names):
        ref_col = ref_matrix[:, idx]
        cur_col = cur_matrix[:, idx]
        psi = compute_psi(ref_col, cur_col)
        ks_stat, ks_p = compute_ks(ref_col, cur_col)
        js_div = compute_js_divergence(ref_col, cur_col)

        if psi >= PSI_CRIT or (ks_p < KS_ALPHA and ks_stat >= 0.25):
            status = "severe"
            severe_count += 1
        elif psi >= PSI_WARN or js_div >= JS_WARN or (ks_p < KS_ALPHA and ks_stat >= 0.14):
            status = "moderate"
            moderate_count += 1
        else:
            status = "stable"

        features.append(
            FeatureDrift(
                feature=fname,
                psi=psi,
                ks_stat=ks_stat,
                ks_pvalue=round(ks_p, 6),
                js_divergence=js_div,
                ref_mean=round(float(ref_col.mean()), 3),
                cur_mean=round(float(cur_col.mean()), 3),
                status=status,
                histogram=histogram_pair(ref_col, cur_col),
            )
        )

    pred_drift = None
    if ref_probs is not None and cur_probs is not None and len(cur_probs) >= 10:
        pred_psi = compute_psi(ref_probs, cur_probs)
        pred_ks, pred_p = compute_ks(ref_probs, cur_probs)
        pred_js = compute_js_divergence(ref_probs, cur_probs)
        pred_drift = {
            "psi": pred_psi,
            "ks_stat": pred_ks,
            "ks_pvalue": round(pred_p, 6),
            "js_divergence": pred_js,
            "ref_mean_prob": round(float(ref_probs.mean()), 4),
            "cur_mean_prob": round(float(cur_probs.mean()), 4),
            "status": "severe" if pred_psi >= PSI_CRIT else "moderate" if pred_psi >= PSI_WARN else "stable",
        }

    overall = "severe" if severe_count >= 1 else "moderate" if moderate_count >= 2 else "stable"
    retrain_recommended = overall == "severe" or (pred_drift is not None and pred_drift["status"] == "severe")

    return {
        "overall_status": overall,
        "severe_features": severe_count,
        "moderate_features": moderate_count,
        "retrain_recommended": retrain_recommended,
        "prediction_drift": pred_drift,
        "features": [f.to_dict() for f in features],
    }
