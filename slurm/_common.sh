# Shared helpers for SLURM job scripts under slurm/.
# Source from any job script:
#   source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../_common.sh"  # one level down
#   source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../../_common.sh" # two levels down
# Or call slurm_resolve_repo_root directly.

slurm_resolve_repo_root() {
  if [[ -n "${BUDDING_DETECTION_ROOT:-}" && -f "${BUDDING_DETECTION_ROOT}/pipeline/main.py" ]]; then
    printf '%s\n' "$BUDDING_DETECTION_ROOT"
    return 0
  fi
  local d
  d="$(cd "$(dirname "${BASH_SOURCE[1]:-${BASH_SOURCE[0]}}")" && pwd)"
  while [[ "$d" != "/" ]]; do
    if [[ -f "$d/pipeline/main.py" ]]; then
      printf '%s\n' "$d"
      return 0
    fi
    d="$(dirname "$d")"
  done
  printf '%s\n' "${HOME}/budding_detection"
}

slurm_path() {
  # Usage: $(slurm_path pipeline/inference/run_all_per_movie.sh)
  local repo
  repo="$(slurm_resolve_repo_root)"
  printf '%s/slurm/%s' "$repo" "$1"
}
