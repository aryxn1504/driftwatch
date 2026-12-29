"""FastAPI application for DriftWatch — MLOps & Statistical Model Monitoring."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field
from sklearn.metrics import accuracy_score, f1_score

from .config import FEATURE_NAMES, FRONTEND_PATH
from .drift import evaluate_dataset_drift
from .registry import ModelRegistry
from .simulator import Scenario, generate_batch, rows_to_dicts
from .store import DriftStore

store = DriftStore()
registry = ModelRegistry()


def _seed_if_empty() -> None:
    registry.bootstrap()
    if store.total_predictions() == 0:
        X, y = generate_batch(180, scenario="healthy", seed=123)
        preds, probs, ver = registry.predict_batch(X)
        dicts = rows_to_dicts(X)
        store.log_predictions(
            [
                {
                    "model_version": ver,
                    "features": d,
                    "prediction": int(p),
                    "probability": float(pr),
                    "actual_label": int(yt),
                    "latency_ms": 1.2,
                    "scenario": "healthy",
                }
                for d, p, pr, yt in zip(dicts, preds, probs, y)
            ]
        )


@asynccontextmanager
async def lifespan(_: FastAPI):
    _seed_if_empty()
    yield


app = FastAPI(
    title="DriftWatch — MLOps & Model Monitoring API",
    description="Monitors prediction logs, latency, feature drift (PSI, KS-test, JS divergence), auto-retraining challengers, and instant model rollback.",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    income_k: float = Field(..., ge=0, le=1000)
    debt_ratio: float = Field(..., ge=0, le=2)
    credit_score: float = Field(..., ge=300, le=850)
    loan_amount_k: float = Field(..., ge=0, le=500)
    delinquencies: float = Field(..., ge=0, le=20)
    utilization_rate: float = Field(..., ge=0, le=1.5)
    actual_label: int | None = Field(default=None, ge=0, le=1)


class SimulateRequest(BaseModel):
    scenario: Scenario = "healthy"
    n_samples: int = Field(default=200, ge=30, le=800)


class RetrainRequest(BaseModel):
    algorithm: str = Field(default="random_forest", pattern="^(logistic_regression|random_forest)$")
    promote_if_better: bool = True


class RollbackRequest(BaseModel):
    version: str | None = None


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_ui():
    if FRONTEND_PATH.exists():
        return FileResponse(FRONTEND_PATH)
    return HTMLResponse("<h1>DriftWatch API running. Visit /docs</h1>")


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "active_version": registry.active_version,
        "versions_count": len(registry.list_versions()),
        "logged_predictions": store.total_predictions(),
    }


@app.post("/api/predict")
def predict(payload: PredictRequest) -> dict[str, Any]:
    feats = {k: float(getattr(payload, k)) for k in FEATURE_NAMES}
    t0 = time.perf_counter()
    pred, prob, ver = registry.predict(feats)
    lat_ms = (time.perf_counter() - t0) * 1000.0
    store.log_predictions(
        [
            {
                "model_version": ver,
                "features": feats,
                "prediction": pred,
                "probability": prob,
                "actual_label": payload.actual_label,
                "latency_ms": round(lat_ms, 3),
                "scenario": "live",
            }
        ]
    )
    return {"model_version": ver, "prediction": pred, "probability": prob, "latency_ms": round(lat_ms, 3)}


@app.post("/api/simulate/batch")
def simulate_batch(payload: SimulateRequest) -> dict[str, Any]:
    X, y = generate_batch(payload.n_samples, scenario=payload.scenario)
    t0 = time.perf_counter()
    preds, probs, ver = registry.predict_batch(X)
    total_ms = (time.perf_counter() - t0) * 1000.0
    avg_lat = round(total_ms / max(len(X), 1), 3)

    dicts = rows_to_dicts(X)
    # Replace production window so the latest batch reflects current incoming traffic clearly
    store.clear_predictions()
    store.log_predictions(
        [
            {
                "model_version": ver,
                "features": d,
                "prediction": int(p),
                "probability": float(pr),
                "actual_label": int(yt),
                "latency_ms": avg_lat,
                "scenario": payload.scenario,
            }
            for d, p, pr, yt in zip(dicts, preds, probs, y)
        ]
    )
    acc = round(float(accuracy_score(y, preds)), 4)
    f1 = round(float(f1_score(y, preds, zero_division=0)), 4)
    return {"scenario": payload.scenario, "samples": len(X), "model_version": ver, "batch_accuracy": acc, "batch_f1": f1, "avg_latency_ms": avg_lat}


@app.get("/api/drift")
def check_drift() -> dict[str, Any]:
    if registry.reference_X is None:
        raise HTTPException(status_code=503, detail="Reference baseline not initialized.")
    cur_X, cur_probs, y_true, lats, _ = store.load_recent_production(limit=300)
    if len(cur_X) < 10:
        raise HTTPException(status_code=400, detail="Need at least 10 logged predictions to compute drift.")

    report = evaluate_dataset_drift(
        registry.reference_X,
        cur_X,
        FEATURE_NAMES,
        ref_probs=registry.reference_probs,
        cur_probs=cur_probs,
    )
    lat_p95 = round(float(np.percentile(lats, 95)), 3) if lats else 0.0
    live_perf = None
    if y_true is not None:
        preds = (cur_probs >= 0.5).astype(int)
        live_perf = {
            "accuracy": round(float(accuracy_score(y_true, preds)), 4),
            "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        }

    report_id = store.save_drift_report(registry.active_version or "unknown", len(cur_X), report)
    return {
        "report_id": report_id,
        "model_version": registry.active_version,
        "sample_count": len(cur_X),
        "latency_p95_ms": lat_p95,
        "live_performance": live_perf,
        **report,
    }


@app.get("/api/drift/history")
def drift_history() -> dict[str, Any]:
    return {"reports": store.list_drift_reports()}


@app.get("/api/models")
def list_models() -> dict[str, Any]:
    return {"active_version": registry.active_version, "models": registry.list_versions()}


@app.post("/api/models/retrain")
def retrain_challenger(payload: RetrainRequest) -> dict[str, Any]:
    cur_X, _, y_true, _, _ = store.load_recent_production(limit=400)
    if registry.reference_X is None or len(cur_X) < 40 or y_true is None:
        raise HTTPException(status_code=400, detail="Need at least 40 labeled production samples to retrain.")

    # Combine clean reference baseline slice + fresh labeled production batch for challenger training
    X_base, y_base = generate_batch(300, scenario="healthy", seed=99)
    X_train = np.vstack([X_base, cur_X])
    y_train = np.concatenate([y_base, y_true])

    champ_before = next(m for m in registry.list_versions() if m["version"] == registry.active_version)
    challenger = registry.train_version(
        X_train,
        y_train,
        algorithm=payload.algorithm,
        trained_on="baseline+production",
        promote=False,
    )

    promoted = False
    if payload.promote_if_better and challenger.f1 >= champ_before["f1"] - 0.01:
        registry.promote(challenger.version, update_reference_X=X_train)
        promoted = True

    return {
        "previous_champion": champ_before,
        "challenger": challenger.to_dict(),
        "promoted": promoted,
        "active_version": registry.active_version,
    }


@app.post("/api/models/rollback")
def rollback_model(payload: RollbackRequest) -> dict[str, Any]:
    try:
        restored = registry.rollback(payload.version)
        return {"rolled_back_to": restored.to_dict(), "active_version": registry.active_version}
    except (KeyError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
