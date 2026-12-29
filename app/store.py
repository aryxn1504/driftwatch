"""SQLite store for prediction logs, drift reports, and alerts (PostgreSQL schema in sql/schema.sql)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import DB_PATH, FEATURE_NAMES


class DriftStore:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    pred_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_version TEXT NOT NULL,
                    features_json TEXT NOT NULL,
                    prediction INTEGER NOT NULL,
                    probability REAL NOT NULL,
                    actual_label INTEGER,
                    latency_ms REAL NOT NULL,
                    scenario TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS drift_reports (
                    report_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_version TEXT NOT NULL,
                    overall_status TEXT NOT NULL,
                    retrain_recommended INTEGER NOT NULL,
                    sample_count INTEGER NOT NULL,
                    report_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def log_predictions(self, rows: list[dict[str, Any]]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO predictions (model_version, features_json, prediction, probability, actual_label, latency_ms, scenario, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        r["model_version"],
                        json.dumps(r["features"]),
                        int(r["prediction"]),
                        float(r["probability"]),
                        int(r["actual_label"]) if r.get("actual_label") is not None else None,
                        float(r["latency_ms"]),
                        r.get("scenario", "live"),
                        now,
                    )
                    for r in rows
                ],
            )

    def load_recent_production(self, limit: int = 300) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, list[float], str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT features_json, probability, actual_label, latency_ms, prediction FROM predictions ORDER BY pred_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        if not rows:
            return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32), np.zeros(0, dtype=np.float32), None, [], "none"

        X = np.array([[json.loads(r["features_json"])[k] for k in FEATURE_NAMES] for r in rows], dtype=np.float32)
        probs = np.array([r["probability"] for r in rows], dtype=np.float32)
        lats = [float(r["latency_ms"]) for r in rows]
        has_labels = all(r["actual_label"] is not None for r in rows)
        y_true = np.array([r["actual_label"] for r in rows], dtype=np.int32) if has_labels else None
        return X, probs, y_true, lats, "ok"

    def save_drift_report(self, model_version: str, sample_count: int, report: dict[str, Any]) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO drift_reports (model_version, overall_status, retrain_recommended, sample_count, report_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (model_version, report["overall_status"], int(report["retrain_recommended"]), sample_count, json.dumps(report), now),
            )
            return int(cur.lastrowid)

    def list_drift_reports(self, limit: int = 12) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT report_id, model_version, overall_status, retrain_recommended, sample_count, created_at FROM drift_reports ORDER BY report_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [{**dict(r), "retrain_recommended": bool(r["retrain_recommended"])} for r in rows]

    def total_predictions(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])

    def clear_predictions(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM predictions")
