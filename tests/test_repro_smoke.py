"""Smoke tests for the public reproduction package layout."""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_required_paths_exist() -> None:
    required = [
        REPO / "setup.sh",
        REPO / "repro.env.example",
        REPO / "pipeline/main.py",
        REPO / "configs/pipeline_config_repro_base.yaml",
        REPO / "pipeline/lineages/mother_assignment/thesis_results/thesis_results_suite.repro.yaml",
        REPO / "slurm/thesis_results/run_python_edge_bootstrap_and_suite.sh",
        REPO / "scripts/validate_user_inputs.py",
        REPO / "scripts/ensure_tarrow_model.py",
        REPO / "bin/smoke_test.sh",
    ]
    missing = [p for p in required if not p.is_file()]
    assert not missing, f"Missing: {missing}"


def test_fixture_layout() -> None:
    smoke = REPO / "fixtures/smoke"
    assert (smoke / "mov1.tif").is_file()
    assert (smoke / "mov_1/early_manual_buds.csv").is_file()
    assert (smoke / "mov_1/bud_mother_rois_propagated_long.csv").is_file()
    assert (smoke / "tarrow_model/model_state.pt").is_file()


def test_resolve_tarrow_checkpoint() -> None:
    from scripts.ensure_tarrow_model import resolve_checkpoint

    root = REPO / "fixtures/smoke/tarrow_model"
    assert resolve_checkpoint(root) is not None
    assert resolve_checkpoint(REPO / "fixtures/smoke/missing_tarrow") is None
