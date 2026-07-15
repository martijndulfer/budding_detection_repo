"""Shared candidate-row collection and optional parallel feature extraction."""

from __future__ import annotations

import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .candidate_generation import candidate_cells_for_event
from .interpretable_v2 import (
    MovieData,
    clean_manual_annotations,
    event_bud_instances,
    extract_features_for_event_candidate,
)

logger = logging.getLogger(__name__)

DEFAULT_CANDIDATE_PARALLEL_WORKERS = 4

_WORKER_STATE: dict[str, Any] = {}


@dataclass(frozen=True)
class CandidateRowTask:
    """One event-candidate row to extract features for."""

    task_index: int
    event_id: int
    t_birth: int
    candidate_cell_id: int
    candidate_generation_rank: int
    manual_mother_cell_id: float
    is_manual_mother: int
    event_has_manual: int
    manual_in_initial_candidates: int
    candidate_was_force_included_manual: int


@dataclass(frozen=True)
class CandidateBuildStats:
    raw_bud_events: int
    labelled_events: int
    candidate_empty_events: int
    manual_missing_from_initial_candidates: int


def resolve_candidate_parallel_workers(cfg: Mapping[str, Any]) -> int:
    """Return configured worker count for per-candidate extraction (>= 1)."""
    feature_build = cfg.get("feature_build", {})
    raw = feature_build.get(
        "candidate_parallel_workers",
        DEFAULT_CANDIDATE_PARALLEL_WORKERS,
    )
    try:
        workers = int(raw)
    except (TypeError, ValueError):
        workers = DEFAULT_CANDIDATE_PARALLEL_WORKERS
    return max(1, workers)


def _init_parallel_worker(state: dict[str, Any]) -> None:
    """Limit nested thread pools and stash shared movie state for workers."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    global _WORKER_STATE
    _WORKER_STATE = state


def _extract_one_candidate_row(
    data: MovieData,
    interp_cfg: Mapping[str, Any],
    task: CandidateRowTask,
    *,
    plan: Any = None,
) -> Dict[str, Any]:
    if plan is None:
        feats = extract_features_for_event_candidate(
            data,
            task.event_id,
            task.candidate_cell_id,
            interp_cfg,
        )
    else:
        from .planned_extraction import extract_features_for_event_candidate_planned

        feats = extract_features_for_event_candidate_planned(
            data,
            task.event_id,
            task.candidate_cell_id,
            interp_cfg,
            plan,
        )

    row: Dict[str, Any] = {
        "movie": data.movie,
        "event_id": int(task.event_id),
        "t_birth": int(task.t_birth),
        "candidate_cell_id": int(task.candidate_cell_id),
        "candidate_generation_rank": int(task.candidate_generation_rank),
        "manual_mother_cell_id": task.manual_mother_cell_id,
        "is_manual_mother": int(task.is_manual_mother),
        "event_has_manual": int(task.event_has_manual),
        "manual_in_initial_candidates": int(task.manual_in_initial_candidates),
        "candidate_was_force_included_manual": int(task.candidate_was_force_included_manual),
    }
    row.update(feats)
    return row


def _parallel_extract_worker(task: CandidateRowTask) -> Tuple[int, Dict[str, Any]]:
    state = _WORKER_STATE
    row = _extract_one_candidate_row(
        state["data"],
        state["interp_cfg"],
        task,
        plan=state.get("plan"),
    )
    return task.task_index, row


def collect_candidate_row_tasks(
    data: MovieData,
    cfg: Mapping[str, Any],
    interp_cfg: Mapping[str, Any],
) -> Tuple[List[CandidateRowTask], CandidateBuildStats]:
    """Enumerate event-candidate pairs without running feature extraction."""
    manual = clean_manual_annotations(data.manual, cfg)
    manual_by_event = dict(zip(manual["event_id"], manual["manual_mother_cell_id"]))

    event_ids = sorted(int(e) for e in data.bud_regions["event_id"].dropna().unique())
    tasks: List[CandidateRowTask] = []
    recall_missing = 0
    labelled_events = 0
    candidate_empty = 0

    force_include_manual = bool(interp_cfg.get("force_include_manual_mother", False))
    strict_drop_missing = bool(cfg.get("feature_build", {}).get("drop_missing_manual_candidates", False))
    if force_include_manual:
        strict_drop_missing = False

    task_index = 0
    for event_id in event_ids:
        candidates = candidate_cells_for_event(data, event_id, cfg, interp_cfg)
        initial_candidates = set(int(c) for c in candidates)
        if not candidates:
            candidate_empty += 1

        manual_mother = manual_by_event.get(event_id)
        manual_in_initial = manual_mother is not None and int(manual_mother) in initial_candidates

        if manual_mother is not None:
            labelled_events += 1
            if int(manual_mother) not in initial_candidates:
                recall_missing += 1
                if strict_drop_missing:
                    continue
                if force_include_manual:
                    candidates = list(candidates) + [int(manual_mother)]

        seen: set[int] = set()
        candidates = [int(c) for c in candidates if not (int(c) in seen or seen.add(int(c)))]

        bud_insts = event_bud_instances(data, event_id)
        t_birth = min((inst.frame for inst in bud_insts), default=-1)

        for rank, cell_id in enumerate(candidates, start=1):
            mother_val = float(manual_mother) if manual_mother is not None else float("nan")
            tasks.append(
                CandidateRowTask(
                    task_index=task_index,
                    event_id=int(event_id),
                    t_birth=int(t_birth),
                    candidate_cell_id=int(cell_id),
                    candidate_generation_rank=int(rank),
                    manual_mother_cell_id=mother_val,
                    is_manual_mother=int(
                        manual_mother is not None and int(cell_id) == int(manual_mother)
                    ),
                    event_has_manual=int(manual_mother is not None),
                    manual_in_initial_candidates=int(bool(manual_in_initial)),
                    candidate_was_force_included_manual=int(
                        manual_mother is not None
                        and int(cell_id) == int(manual_mother)
                        and int(cell_id) not in initial_candidates
                    ),
                )
            )
            task_index += 1

    stats = CandidateBuildStats(
        raw_bud_events=len(event_ids),
        labelled_events=labelled_events,
        candidate_empty_events=candidate_empty,
        manual_missing_from_initial_candidates=recall_missing,
    )
    return tasks, stats


def log_candidate_build_stats(movie: str, stats: CandidateBuildStats) -> None:
    print(
        f"[{movie}] raw_bud_events={stats.raw_bud_events} "
        f"labelled_events={stats.labelled_events} "
        f"candidate_empty_events={stats.candidate_empty_events} "
        f"manual_missing_from_initial_candidates={stats.manual_missing_from_initial_candidates}"
    )
    if stats.labelled_events:
        missing_rate = stats.manual_missing_from_initial_candidates / stats.labelled_events
        print(f"[{movie}] initial_candidate_recall={1.0 - missing_rate:.3f}")


def extract_candidate_rows(
    data: MovieData,
    cfg: Mapping[str, Any],
    interp_cfg: Mapping[str, Any],
    tasks: Sequence[CandidateRowTask],
    *,
    plan: Any = None,
    parallel_workers: int | None = None,
) -> List[Dict[str, Any]]:
    """Extract feature rows for ``tasks``, optionally in parallel."""
    if not tasks:
        return []

    workers = (
        max(1, int(parallel_workers))
        if parallel_workers is not None
        else resolve_candidate_parallel_workers(cfg)
    )
    workers = min(workers, len(tasks))

    if workers == 1:
        return [
            _extract_one_candidate_row(data, interp_cfg, task, plan=plan) for task in tasks
        ]

    logger.info(
        "Parallel candidate feature extraction with %d workers (%d tasks, movie=%s)",
        workers,
        len(tasks),
        data.movie,
    )
    state = {"data": data, "interp_cfg": interp_cfg, "plan": plan}
    indexed_rows: dict[int, Dict[str, Any]] = {}
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_parallel_worker,
        initargs=(state,),
    ) as pool:
        futures = [pool.submit(_parallel_extract_worker, task) for task in tasks]
        for future in as_completed(futures):
            task_index, row = future.result()
            indexed_rows[task_index] = row

    return [indexed_rows[i] for i in range(len(tasks))]
