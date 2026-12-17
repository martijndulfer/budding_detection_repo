#!/usr/bin/env bash
# Local Ubuntu launcher for manual_annotation_v2 (no ImageJ required).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [[ -n "${BUDDING_VENV:-}" && -f "${BUDDING_VENV}/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${BUDDING_VENV}/bin/activate"
elif [[ -f "$ROOT/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/.venv/bin/activate"
fi

PYTHON="${PYTHON:-python3}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

if ! "$PYTHON" -c "import napari, tifffile, pandas, numpy" 2>/dev/null; then
  echo "Missing dependencies. Install with:" >&2
  echo "  pip install -r requirements-manual-annotation.txt" >&2
  exit 1
fi

if [[ $# -eq 0 ]]; then
  exec "$PYTHON" -m manual_annotation_v2 demo --out "$ROOT/manual_annotation_v2_demo"
fi
exec "$PYTHON" -m manual_annotation_v2 "$@"
