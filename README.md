# DriftWatch — Lightweight MLOps & Model Monitoring Dashboard

A **Python + FastAPI + SciPy + scikit-learn** MLOps platform that serves a versioned credit-risk model, logs predictions & latency, detects **data and prediction drift** with **PSI**, **two-sample KS-test**, and **Jensen-Shannon divergence**, triggers **Champion/Challenger retraining**, and supports **one-click version rollback**.

## Architecture

```text
Live Prediction Traffic (POST /api/predict | Traffic Scenario Simulator)
   └─▶ Model Registry & Serving (v1.0, v2.0, ... · active Champion pointer)
          ├─▶ Prediction Logger (features, class/prob, latency_ms, optional actual_label)
          └─▶ Statistical Drift Engine (scipy + numpy):
                • PSI (Population Stability Index: <0.10 stable, 0.10–0.25 moderate, >=0.25 severe)
                • Two-sample Kolmogorov-Smirnov test (KS stat + p-value)
                • Jensen-Shannon Divergence (bounded [0, 1])
                • Prediction-probability PSI + latency p95 + live labeled F1/Accuracy
                     └─▶ Auto-Retrain Challenger (RandomForest / LogisticRegression)
                            └─▶ Promote if better OR instant Rollback to any previous version
```

## Measured Scenario Snapshot (250-sample incoming batches vs. 600-sample reference)

| Scenario | Overall Status | Severe Features | Pred Prob PSI | Retrain Triggered |
|---|---|---:|---:|---|
| `healthy` | `stable` | `0 / 6` | `0.0291` | `False` |
| `covariate_drift` | `severe` | `6 / 6` | `3.2820` | `True` |
| `severe_drift` | `severe` | `6 / 6` | `9.7793` | `True` |
| `concept_drift` | `stable` *(expected!)* | `0 / 6` | `0.0291` | `False` *(input-only)* |

> **Why `concept_drift` reports `stable` on input PSI:** Pure concept drift shifts `P(y|X)` while `P(X)` stays unchanged. Feature/prediction-distribution monitors catch **covariate drift** immediately, whereas **concept drift** requires delayed ground-truth labels (`actual_label`) to detect performance decay.

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Pure-black MLOps dashboard with drift matrix, dual histograms & rollback UI |
| `GET` | `/health` | Active champion version, total versions, logged predictions |
| `POST` | `/api/predict` | Score a single sample and log features, prob, latency & optional label |
| `POST` | `/api/simulate/batch` | Inject `healthy`, `covariate_drift`, `severe_drift`, or `concept_drift` batch |
| `GET` | `/api/drift` | Run PSI, KS-test, JS divergence, prediction drift, and live F1 report |
| `GET` | `/api/drift/history` | List persisted drift reports |
| `GET` | `/api/models` | List all registered model versions and statuses |
| `POST` | `/api/models/retrain` | Train challenger on baseline + fresh production data and optionally promote |
| `POST` | `/api/models/rollback` | Instantly switch active champion back to any previous version |

## Run Locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8002
```

Open `http://127.0.0.1:8002/` to inject drift scenarios, click any feature row to compare Reference vs. Production histograms, retrain a Random Forest challenger, and roll back versions live.

### Run Tests & Docker Compose

```bash
pytest -v
docker compose up --build
```

Production PostgreSQL schema is provided in `sql/schema.sql`.
