#!/usr/bin/env bash
# Quick local smoke test for the SHBoost 2024 training pipeline:
#   1) build a small synthetic training set (full schema, no S3 download)
#   2) start a local MLflow server if one is not already listening
#   3) run one end-to-end training run on the synthetic sample
#
# Usage:  scripts/run_smoke.sh            (override with PYTHON=..., SMOKE_N=..., SMOKE_LABEL=...)
# Output: everything is written to .smoke/ (log, mlruns, mlflow.db, prediction pngs).
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT=$PWD

PY=${PYTHON:-python3}
PORT=${SMOKE_MLFLOW_PORT:-5000}
N=${SMOKE_N:-2000}
LABEL=${SMOKE_LABEL:-0}
WORK="$ROOT/.smoke"
DATA="$WORK/data/sample_smoke.parq"

rm -rf "$WORK"
mkdir -p "$WORK/data"

echo "== 1/3 create synthetic sample ($N rows)"
"$PY" scripts/make_sample_parquet.py --n "$N" --out "$DATA"

echo "== 2/3 MLflow server on 127.0.0.1:$PORT"
export MLFLOW_TRACKING_URI="http://127.0.0.1:$PORT"
SERVER_PID=""
cleanup() {
  [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT

if ! curl -sf "$MLFLOW_TRACKING_URI/health" >/dev/null 2>&1; then
  "$PY" -m mlflow server \
    --host 127.0.0.1 --port "$PORT" \
    --backend-store-uri "sqlite:///$WORK/mlflow.db" \
    --default-artifact-root "$WORK/mlruns" >"$WORK/mlflow.log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 60); do
    curl -sf "$MLFLOW_TRACKING_URI/health" >/dev/null 2>&1 && break
    sleep 1
  done
  if ! curl -sf "$MLFLOW_TRACKING_URI/health" >/dev/null 2>&1; then
    echo "ERROR: MLflow server did not start, see $WORK/mlflow.log" >&2
    tail -n 20 "$WORK/mlflow.log" >&2
    exit 1
  fi
else
  echo "using already running MLflow server"
fi

echo "== 3/3 train on the sample (label index $LABEL, 100% of sample)"
# run from $WORK so the prediction pngs do not overwrite the ones in the repo root
(
  cd "$WORK"
  SH24_DATA="$DATA" "$PY" "$ROOT/src/mlflowxgb.py" "$LABEL" 100
)

echo "== smoke test OK; outputs in $WORK"
