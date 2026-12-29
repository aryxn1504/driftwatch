-- PostgreSQL 16 schema for DriftWatch production deployments

CREATE TABLE IF NOT EXISTS model_versions (
  version TEXT PRIMARY KEY,
  algorithm TEXT NOT NULL,
  accuracy DOUBLE PRECISION NOT NULL,
  f1 DOUBLE PRECISION NOT NULL,
  roc_auc DOUBLE PRECISION NOT NULL,
  train_samples INTEGER NOT NULL,
  trained_on TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('champion', 'challenger', 'archived')),
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS predictions (
  pred_id BIGSERIAL PRIMARY KEY,
  model_version TEXT NOT NULL REFERENCES model_versions(version),
  features_json JSONB NOT NULL,
  prediction INTEGER NOT NULL,
  probability DOUBLE PRECISION NOT NULL,
  actual_label INTEGER,
  latency_ms DOUBLE PRECISION NOT NULL,
  scenario TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_predictions_version_time ON predictions(model_version, created_at DESC);

CREATE TABLE IF NOT EXISTS drift_reports (
  report_id BIGSERIAL PRIMARY KEY,
  model_version TEXT NOT NULL REFERENCES model_versions(version),
  overall_status TEXT NOT NULL CHECK (overall_status IN ('stable', 'moderate', 'severe')),
  retrain_recommended BOOLEAN NOT NULL,
  sample_count INTEGER NOT NULL,
  report_json JSONB NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
