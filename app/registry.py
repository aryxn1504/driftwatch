"""In-process Model Registry with Champion/Challenger training, promotion, and instant rollback."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import FEATURE_NAMES
from .simulator import generate_batch


@dataclass
class ModelVersion:
    version: str
    algorithm: str
    accuracy: float
    f1: float
    roc_auc: float
    train_samples: int
    trained_on: str
    status: str  # "champion" | "challenger" | "archived"
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ModelRegistry:
    def __init__(self) -> None:
        self._models: dict[str, Any] = {}
        self._meta: dict[str, ModelVersion] = {}
        self._order: list[str] = []
        self.active_version: str | None = None
        self.reference_X: np.ndarray | None = None
        self.reference_probs: np.ndarray | None = None
        self._counter = 0

    def _next_version(self) -> str:
        self._counter += 1
        return f"v{self._counter}.0"

    def _build_estimator(self, algorithm: str) -> Any:
        if algorithm == "random_forest":
            return RandomForestClassifier(n_estimators=120, max_depth=8, random_state=42)
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=500, random_state=42)),
            ]
        )

    def train_version(
        self,
        X: np.ndarray,
        y: np.ndarray,
        algorithm: str = "logistic_regression",
        trained_on: str = "baseline",
        promote: bool = False,
    ) -> ModelVersion:
        X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
        est = self._build_estimator(algorithm)
        est.fit(X_tr, y_tr)

        probs = est.predict_proba(X_val)[:, 1]
        preds = (probs >= 0.5).astype(int)

        ver = self._next_version()
        meta = ModelVersion(
            version=ver,
            algorithm=algorithm,
            accuracy=round(float(accuracy_score(y_val, preds)), 4),
            f1=round(float(f1_score(y_val, preds, zero_division=0)), 4),
            roc_auc=round(float(roc_auc_score(y_val, probs)), 4),
            train_samples=int(len(X)),
            trained_on=trained_on,
            status="challenger",
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self._models[ver] = est
        self._meta[ver] = meta
        self._order.append(ver)

        if self.active_version is None or promote:
            self.promote(ver, update_reference_X=X if self.reference_X is None else None)

        return meta

    def promote(self, version: str, update_reference_X: np.ndarray | None = None) -> ModelVersion:
        if version not in self._models:
            raise KeyError(f"Model version '{version}' not found.")
        if self.active_version and self.active_version in self._meta:
            self._meta[self.active_version].status = "archived"
        self.active_version = version
        self._meta[version].status = "champion"
        if update_reference_X is not None:
            self.reference_X = update_reference_X.astype(np.float32)
            self.reference_probs = self._models[version].predict_proba(self.reference_X)[:, 1].astype(np.float32)
        return self._meta[version]

    def rollback(self, target_version: str | None = None) -> ModelVersion:
        if not self.active_version:
            raise RuntimeError("No active model version to roll back from.")
        if target_version is None:
            candidates = [v for v in reversed(self._order) if v != self.active_version]
            if not candidates:
                raise RuntimeError("No previous model version available for rollback.")
            target_version = candidates[0]
        return self.promote(target_version)

    def predict(self, features_dict: dict[str, float]) -> tuple[int, float, str]:
        if not self.active_version:
            raise RuntimeError("No active model loaded.")
        vec = np.array([[float(features_dict[k]) for k in FEATURE_NAMES]], dtype=np.float32)
        prob = float(self._models[self.active_version].predict_proba(vec)[0, 1])
        pred = 1 if prob >= 0.5 else 0
        return pred, round(prob, 4), self.active_version

    def predict_batch(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
        if not self.active_version:
            raise RuntimeError("No active model loaded.")
        probs = self._models[self.active_version].predict_proba(X)[:, 1].astype(np.float32)
        preds = (probs >= 0.5).astype(np.int32)
        return preds, probs, self.active_version

    def list_versions(self) -> list[dict[str, Any]]:
        return [self._meta[v].to_dict() for v in reversed(self._order)]

    def bootstrap(self) -> None:
        if self._order:
            return
        X, y = generate_batch(600, scenario="healthy", seed=42)
        self.train_version(X, y, algorithm="logistic_regression", trained_on="baseline-healthy", promote=True)
