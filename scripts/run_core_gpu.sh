#!/usr/bin/env bash
set -euo pipefail

CONFIG="configs/core_benchmark.yaml"
if [[ $# -gt 0 && "${1}" != -* ]]; then
  CONFIG="$1"
  shift
fi

ALLOW_CPU=false
SKIP_PRE_DRY_RUN=false
DRY_RUN_MODE_ARGS=()
EXTRA_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --allow-cpu)
      ALLOW_CPU=true
      ;;
    --restart|--retry-failed)
      DRY_RUN_MODE_ARGS+=("$arg")
      EXTRA_ARGS+=("$arg")
      ;;
    --report-only|--dry-run)
      SKIP_PRE_DRY_RUN=true
      EXTRA_ARGS+=("$arg")
      ;;
    *)
      echo "Unknown option: $arg" >&2
      echo "Usage: $0 [CONFIG] [--allow-cpu] [--restart|--retry-failed] [--report-only] [--dry-run]" >&2
      exit 2
      ;;
  esac
done

if [[ ! -f "$CONFIG" ]]; then
  echo "Config file not found: $CONFIG" >&2
  exit 1
fi

if command -v robust-tabular >/dev/null 2>&1; then
  CLI="robust-tabular"
  PYTHON_BIN="python3"
elif [[ -x ".venv/bin/robust-tabular" ]]; then
  CLI=".venv/bin/robust-tabular"
  PYTHON_BIN=".venv/bin/python"
else
  echo "robust-tabular CLI not found. Activate your venv or run: pip install -e '.[all,dev]'" >&2
  exit 1
fi

if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  echo "GPU detected:"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
elif [[ "$ALLOW_CPU" == "true" ]]; then
  echo "Warning: no NVIDIA GPU detected; continuing on CPU because --allow-cpu was passed."
else
  echo "No NVIDIA GPU detected via nvidia-smi." >&2
  echo "Run on a CUDA GPU machine (e.g. Colab/Kaggle with notebooks/run_core_benchmark.ipynb) or pass --allow-cpu." >&2
  exit 1
fi

if [[ "$SKIP_PRE_DRY_RUN" != "true" ]]; then
  "$CLI" "$CONFIG" --dry-run ${DRY_RUN_MODE_ARGS[@]+"${DRY_RUN_MODE_ARGS[@]}"}
fi

"$CLI" "$CONFIG" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

OUTPUT_DIR="$("$PYTHON_BIN" -c 'import sys, yaml; print((yaml.safe_load(open(sys.argv[1])) or {}).get("output_dir", "results"))' "$CONFIG")"
echo "Done. Key outputs in $OUTPUT_DIR:"
echo "  - Report:  $OUTPUT_DIR/REPORT.md"
echo "  - Summary: $OUTPUT_DIR/summary.csv"
echo "  - Figures: $OUTPUT_DIR/figures/"
