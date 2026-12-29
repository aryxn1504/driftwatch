"""Deterministic synthetic credit-risk data generator (clean baseline, covariate drift, concept drift)."""

from __future__ import annotations

from typing import Literal

import numpy as np

from .config import FEATURE_NAMES

Scenario = Literal["healthy", "covariate_drift", "severe_drift", "concept_drift"]


def _label_probabilities(X: np.ndarray, concept_shift: bool = False) -> np.ndarray:
    income, debt, credit, loan, delinq, util = X.T
    if not concept_shift:
        logit = (
            -1.4
            + 2.4 * debt
            + 1.9 * util
            + 0.75 * delinq
            + 0.025 * loan
            - 0.008 * (credit - 650)
            - 0.012 * income
        )
    else:
        # Macro downturn: lower credit resilience & debt ratio hits default risk much harder
        logit = (
            0.2
            + 3.6 * debt
            + 2.5 * util
            + 1.0 * delinq
            + 0.04 * loan
            - 0.011 * (credit - 670)
            - 0.008 * income
        )
    return 1.0 / (1.0 + np.exp(-np.clip(logit, -15, 15)))


def generate_batch(n_samples: int = 250, scenario: Scenario = "healthy", seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)

    if scenario == "healthy" or scenario == "concept_drift":
        income = np.clip(rng.normal(78, 22, n_samples), 18, 200)
        debt = np.clip(rng.normal(0.32, 0.12, n_samples), 0.05, 0.85)
        credit = np.clip(rng.normal(690, 55, n_samples), 480, 840)
        loan = np.clip(rng.normal(24, 10, n_samples), 2, 85)
        delinq = np.clip(rng.poisson(0.45, n_samples), 0, 6)
        util = np.clip(rng.normal(0.34, 0.15, n_samples), 0.02, 0.98)
    elif scenario == "covariate_drift":
        # Moderate shift (recession tightening)
        income = np.clip(rng.normal(66, 20, n_samples), 16, 180)
        debt = np.clip(rng.normal(0.44, 0.14, n_samples), 0.08, 0.92)
        credit = np.clip(rng.normal(650, 60, n_samples), 440, 820)
        loan = np.clip(rng.normal(31, 12, n_samples), 4, 95)
        delinq = np.clip(rng.poisson(0.9, n_samples), 0, 7)
        util = np.clip(rng.normal(0.49, 0.17, n_samples), 0.05, 0.99)
    else:  # severe_drift
        income = np.clip(rng.normal(52, 18, n_samples), 14, 140)
        debt = np.clip(rng.normal(0.58, 0.14, n_samples), 0.15, 0.96)
        credit = np.clip(rng.normal(605, 65, n_samples), 400, 790)
        loan = np.clip(rng.normal(39, 14, n_samples), 5, 110)
        delinq = np.clip(rng.poisson(1.6, n_samples), 0, 8)
        util = np.clip(rng.normal(0.67, 0.16, n_samples), 0.12, 0.99)

    X = np.column_stack([income, debt, credit, loan, delinq, util]).astype(np.float32)
    probs = _label_probabilities(X, concept_shift=(scenario == "concept_drift"))
    y = (rng.random(n_samples) < probs).astype(np.int32)
    return X, y


def rows_to_dicts(X: np.ndarray) -> list[dict[str, float]]:
    return [
        {name: round(float(val), 4) for name, val in zip(FEATURE_NAMES, row)}
        for row in X
    ]
