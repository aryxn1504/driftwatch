"""Unit and API integration tests for DriftWatch."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from app.config import FEATURE_NAMES
from app.drift import compute_js_divergence, compute_ks, compute_psi, evaluate_dataset_drift
from app.main import app
from app.simulator import generate_batch


def test_psi_distinguishes_stable_from_drifted():
    rng = np.random.default_rng(7)
    ref = rng.normal(0, 1, 500)
    same = rng.normal(0, 1, 300)
    shifted = rng.normal(1.8, 1.2, 300)
    assert compute_psi(ref, same) < 0.12
    assert compute_psi(ref, shifted) > 0.25


def test_ks_and_js_detect_shift():
    rng = np.random.default_rng(11)
    ref = rng.normal(10, 2, 400)
    shifted = rng.normal(16, 2.5, 400)
    ks_stat, p_val = compute_ks(ref, shifted)
    js_div = compute_js_divergence(ref, shifted)
    assert ks_stat > 0.5
    assert p_val < 1e-6
    assert js_div > 0.25


def test_evaluate_dataset_drift_flags_retrain():
    ref_X, _ = generate_batch(400, scenario="healthy", seed=1)
    cur_X, _ = generate_batch(250, scenario="severe_drift", seed=2)
    report = evaluate_dataset_drift(ref_X, cur_X, FEATURE_NAMES)
    assert report["overall_status"] == "severe"
    assert report["retrain_recommended"] is True
    assert report["severe_features"] >= 2


def test_api_full_mlops_lifecycle():
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["active_version"] == "v1.0"

        # Single prediction logging
        pred = client.post(
            "/api/predict",
            json={
                "income_k": 82,
                "debt_ratio": 0.28,
                "credit_score": 710,
                "loan_amount_k": 18,
                "delinquencies": 0,
                "utilization_rate": 0.25,
                "actual_label": 0,
            },
        )
        assert pred.status_code == 200
        assert 0.0 <= pred.json()["probability"] <= 1.0

        # Inject severe drift -> detect drift
        sim = client.post("/api/simulate/batch", json={"scenario": "severe_drift", "n_samples": 200})
        assert sim.status_code == 200
        drift = client.get("/api/drift")
        assert drift.status_code == 200
        assert drift.json()["overall_status"] == "severe"
        assert drift.json()["retrain_recommended"] is True

        # Retrain challenger and roll back
        rt = client.post("/api/models/retrain", json={"algorithm": "random_forest", "promote_if_better": True})
        assert rt.status_code == 200
        assert rt.json()["challenger"]["version"] == "v2.0"

        rb = client.post("/api/models/rollback", json={"version": "v1.0"})
        assert rb.status_code == 200
        assert rb.json()["active_version"] == "v1.0"
