#!/usr/bin/env bash
# scripts/run_all_experiments.sh
#
# End-to-end orchestrator. Runs Experiment 1 + Experiment 2 on the chosen
# device, then invokes the analysis pass to refresh tables and figures.
#
# Usage:
#   ./scripts/run_all_experiments.sh --device m2
#   ./scripts/run_all_experiments.sh --device jetson
#   ./scripts/run_all_experiments.sh --device m2 --smoke    # quick sanity run
#   ./scripts/run_all_experiments.sh --device m2 --skip-analysis
#
# This script does NOT change the system power mode on Jetson — that is a
# manual step (sudo nvpmodel / sudo jetson_clocks) so it stays explicit.
# The script will warn if it detects a non-MAXN configuration on Jetson.

set -euo pipefail

DEVICE=""
SMOKE=0
SKIP_ANALYSIS=0
EXTRA_ARGS=()

usage() {
  cat <<EOF
Usage: $0 --device {m2|jetson} [--smoke] [--skip-analysis] [-- ...passthrough]

Options:
  --device DEV        Required. m2 or jetson.
  --smoke             Run the 'smoke' experiment (1 prompt, 1 rep) for sanity.
  --skip-analysis     Don't run analyze_results.py at the end.
  -- ...              Anything after a literal '--' is forwarded to run_benchmark.py.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --device)
      DEVICE="$2"; shift 2 ;;
    --smoke)
      SMOKE=1; shift ;;
    --skip-analysis)
      SKIP_ANALYSIS=1; shift ;;
    -h|--help)
      usage; exit 0 ;;
    --)
      shift; EXTRA_ARGS+=("$@"); break ;;
    *)
      echo "Unknown arg: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ -z "$DEVICE" ]]; then
  usage; exit 1
fi
if [[ "$DEVICE" != "m2" && "$DEVICE" != "jetson" ]]; then
  echo "ERROR: --device must be 'm2' or 'jetson'" >&2; exit 1
fi

PYTHON="${PYTHON:-python3}"

# Ensure repo root.
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

if [[ ! -d data/raw ]]; then
  mkdir -p data/raw/stdout data/raw/stderr data/raw/tegrastats
fi

# Jetson sanity checks.
if [[ "$DEVICE" == "jetson" ]]; then
  if ! command -v tegrastats >/dev/null 2>&1; then
    echo "WARNING: tegrastats not on PATH. Energy measurements will be missing." >&2
  fi
  if command -v nvpmodel >/dev/null 2>&1; then
    NV_MODE_LINE="$(sudo nvpmodel -q 2>/dev/null | grep -E '^NV Power Mode' || true)"
    if ! echo "$NV_MODE_LINE" | grep -q "MAXN"; then
      echo "WARNING: Jetson is not in MAXN power mode." >&2
      echo "         For headline runs: sudo nvpmodel -m 0 && sudo jetson_clocks" >&2
    fi
  fi
fi

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"

run_experiment() {
  local exp_name="$1"
  local out_path="data/raw/run_${STAMP}_${DEVICE}_${exp_name}.jsonl"
  echo "[run_all] running ${exp_name} on ${DEVICE} -> ${out_path}"
  "${PYTHON}" scripts/run_benchmark.py \
    --device "${DEVICE}" \
    --experiment "${exp_name}" \
    --output "${out_path}" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
}

if [[ "$SMOKE" -eq 1 ]]; then
  run_experiment "smoke"
else
  run_experiment "experiment_1_efficiency"
  run_experiment "experiment_2_sequence_length"
fi

if [[ "$SKIP_ANALYSIS" -eq 0 ]]; then
  echo "[run_all] running analysis"
  "${PYTHON}" scripts/analyze_results.py \
    --raw-dir data/raw \
    --output-dir results
fi

echo "[run_all] done."
