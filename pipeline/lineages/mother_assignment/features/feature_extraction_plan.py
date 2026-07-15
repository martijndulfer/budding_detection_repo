"""Resolve minimal feature-extraction plans (family, column, and block layers)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import FrozenSet, Iterable, Mapping, Sequence

from mother_assignment.features.interpretable_v2 import ALL_FEATURE_COLUMNS, FEATURE_FAMILIES
from mother_assignment.models.feature_sets import FEATURE_SETS, get_feature_set

METADATA_COLUMNS = frozenset(
    {
        "movie",
        "event_id",
        "t_birth",
        "candidate_cell_id",
        "candidate_generation_rank",
        "manual_mother_cell_id",
        "is_manual_mother",
        "event_has_manual",
        "manual_in_initial_candidates",
        "candidate_was_force_included_manual",
    }
)


class ExtractionBlock(str, Enum):
    """Coarse computation units with explicit dependencies (layer 3)."""

    SETUP = "setup"
    CONTACT_LOOP = "contact_loop"
    MOTION = "motion"
    MOTHER_PLAUSIBILITY = "mother_plausibility"
    NECK_IMAGE = "neck_image"
    DEFORMATION = "deformation"
    DERIV_COUPLING = "deriv_coupling"


# Layer 3: which blocks must run before a requested block.
BLOCK_DEPENDS: dict[ExtractionBlock, frozenset[ExtractionBlock]] = {
    ExtractionBlock.SETUP: frozenset(),
    ExtractionBlock.CONTACT_LOOP: frozenset({ExtractionBlock.SETUP}),
    ExtractionBlock.MOTION: frozenset({ExtractionBlock.CONTACT_LOOP}),
    ExtractionBlock.MOTHER_PLAUSIBILITY: frozenset({ExtractionBlock.CONTACT_LOOP}),
    ExtractionBlock.NECK_IMAGE: frozenset({ExtractionBlock.SETUP}),
    ExtractionBlock.DEFORMATION: frozenset({ExtractionBlock.SETUP}),
    ExtractionBlock.DERIV_COUPLING: frozenset({ExtractionBlock.SETUP}),
}

# Layer 1: map each output column to its primary family.
COLUMN_TO_FAMILY: dict[str, str] = {}
for _family, _cols in FEATURE_FAMILIES.items():
    for _col in _cols:
        COLUMN_TO_FAMILY[_col] = _family

# Layer 3: map families (and special columns) to blocks.
FAMILY_TO_BLOCKS: dict[str, frozenset[ExtractionBlock]] = {
    "contact_geometry": frozenset({ExtractionBlock.CONTACT_LOOP}),
    "motion": frozenset({ExtractionBlock.MOTION}),
    "mother_plausibility": frozenset({ExtractionBlock.MOTHER_PLAUSIBILITY}),
    "image_neck": frozenset({ExtractionBlock.NECK_IMAGE}),
    "candidate_deformation": frozenset({ExtractionBlock.DEFORMATION}),
    "derivative_coupling": frozenset({ExtractionBlock.DERIV_COUPLING}),
}

# Layer 2: deriv per-frame measurement attrs required per column.
DERIV_COLUMN_TO_MEASUREMENTS: dict[str, frozenset[str]] = {
    "deriv_path_cost_early": frozenset({"path"}),
    "deriv_path_cost_pre_to_early_delta": frozenset({"path"}),
    "deriv_gradient_barrier_early": frozenset({"barrier"}),
    "deriv_gradient_barrier_pre_to_early_delta": frozenset({"barrier"}),
    "deriv_axis_derivative_alignment_early": frozenset({"axis"}),
    "deriv_axis_derivative_alignment_pre_to_early_delta": frozenset({"axis"}),
    "deriv_laplacian_neck_structure_early": frozenset({"laplacian"}),
    "deriv_laplacian_neck_structure_pre_to_early_delta": frozenset({"laplacian"}),
    "deriv_contact_stability_early": frozenset({"contact"}),
    "deriv_contact_stability_pre_to_early_delta": frozenset({"contact"}),
    "deriv_valid_fraction": frozenset(),
}


def _columns_for_names(names: Iterable[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for name in names:
        if not name or name in seen:
            continue
        if name in FEATURE_SETS:
            for col in get_feature_set(name, available_columns=None):
                if col not in seen:
                    out.append(col)
                    seen.add(col)
        elif name in COLUMN_TO_FAMILY or name in ALL_FEATURE_COLUMNS:
            if name not in seen:
                out.append(name)
                seen.add(name)
        else:
            raise KeyError(f"Unknown feature-set or column name {name!r}")
    return out


def _closure_blocks(blocks: Iterable[ExtractionBlock]) -> frozenset[ExtractionBlock]:
    enabled: set[ExtractionBlock] = set()
    stack = list(blocks)
    while stack:
        block = stack.pop()
        if block in enabled:
            continue
        enabled.add(block)
        for dep in BLOCK_DEPENDS.get(block, frozenset()):
            if dep not in enabled:
                stack.append(dep)
    return frozenset(enabled)


@dataclass(frozen=True)
class ExtractionPlan:
    """Minimal extraction closure for a requested feature set or column list."""

    feature_set: str | None
    requested_columns: tuple[str, ...]
    enabled_families: frozenset[str]
    enabled_blocks: frozenset[ExtractionBlock]
    deformation_columns: frozenset[str]
    deriv_columns: frozenset[str]
    deriv_measurements: frozenset[str]
    contact_columns: frozenset[str]
    motion_columns: frozenset[str]
    neck_columns: frozenset[str]
    mother_columns: frozenset[str]
    output_columns: tuple[str, ...] = field(default=())

    @property
    def is_full(self) -> bool:
        return len(self.requested_columns) >= len(ALL_FEATURE_COLUMNS)

    def needs(self, block: ExtractionBlock) -> bool:
        return block in self.enabled_blocks

    def zero_fill(self) -> dict[str, float]:
        return {c: 0.0 for c in self.output_columns}


def resolve_extraction_plan(
    feature_set_or_columns: str | Sequence[str],
    *,
    extra_columns: Sequence[str] = (),
) -> ExtractionPlan:
    """Build a 3-layer extraction plan from a feature-set name or explicit columns."""
    if isinstance(feature_set_or_columns, str):
        feature_set = feature_set_or_columns
        requested = _columns_for_names([feature_set, *extra_columns])
    else:
        feature_set = None
        requested = _columns_for_names([*feature_set_or_columns, *extra_columns])

    enabled_families = frozenset(
        COLUMN_TO_FAMILY[c] for c in requested if c in COLUMN_TO_FAMILY
    )
    primary_blocks: set[ExtractionBlock] = set()
    for family in enabled_families:
        primary_blocks.update(FAMILY_TO_BLOCKS.get(family, frozenset()))

    enabled_blocks = _closure_blocks(primary_blocks)

    deformation_columns = frozenset(
        c for c in requested if COLUMN_TO_FAMILY.get(c) == "candidate_deformation"
    )
    deriv_columns = frozenset(
        c for c in requested if COLUMN_TO_FAMILY.get(c) == "derivative_coupling"
    )
    contact_columns = frozenset(
        c for c in requested if COLUMN_TO_FAMILY.get(c) == "contact_geometry"
    )
    motion_columns = frozenset(
        c for c in requested if COLUMN_TO_FAMILY.get(c) == "motion"
    )
    neck_columns = frozenset(
        c for c in requested if COLUMN_TO_FAMILY.get(c) == "image_neck"
    )
    mother_columns = frozenset(
        c for c in requested if COLUMN_TO_FAMILY.get(c) == "mother_plausibility"
    )

    deriv_measurements: set[str] = set()
    for col in deriv_columns:
        deriv_measurements.update(DERIV_COLUMN_TO_MEASUREMENTS.get(col, frozenset()))

    return ExtractionPlan(
        feature_set=feature_set,
        requested_columns=tuple(requested),
        enabled_families=enabled_families,
        enabled_blocks=enabled_blocks,
        deformation_columns=deformation_columns,
        deriv_columns=deriv_columns,
        deriv_measurements=frozenset(deriv_measurements),
        contact_columns=contact_columns,
        motion_columns=motion_columns,
        neck_columns=neck_columns,
        mother_columns=mother_columns,
        output_columns=tuple(requested),
    )


def full_extraction_plan() -> ExtractionPlan:
    return resolve_extraction_plan(list(ALL_FEATURE_COLUMNS))


def plan_summary(plan: ExtractionPlan) -> dict[str, object]:
    return {
        "feature_set": plan.feature_set,
        "n_requested": len(plan.requested_columns),
        "enabled_families": sorted(plan.enabled_families),
        "enabled_blocks": sorted(b.value for b in plan.enabled_blocks),
        "skipped_families": sorted(set(FEATURE_FAMILIES) - set(plan.enabled_families)),
        "deformation_columns": sorted(plan.deformation_columns),
        "deriv_columns": sorted(plan.deriv_columns),
        "deriv_measurements": sorted(plan.deriv_measurements),
    }
