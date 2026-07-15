"""Track upstream step reruns and force downstream pipeline steps to refresh."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# Ordered pipeline phase ids (see docs/pipeline_flow.md and ``pipeline.phases``).
# Note: IDs represent runtime dependency order for cascade invalidation, not
# module filename order. For example, STEP_SEGMENTATION=3 maps to
# ``step4_segment_cells``, while STEP_BUDDING=4 maps to
# ``step3_preprocess_features``.
STEP_SEGMENTATION_PREPROCESS = 0
STEP_TARROW = 1
STEP_FEATURES = 2
STEP_SEGMENTATION = 3
STEP_BUDDING = 4
STEP_ANNOTATION = 5
STEP_LINEAGE = 6
STEP_VISUALIZATION = 7
STEP_VALIDATION = 8


class PipelineCascade:
    """When step *N* runs, all steps with id > N must not be skipped."""

    def __init__(self) -> None:
        self._invalidated_through: int | None = None

    def note_step_ran(self, step_id: int) -> None:
        """Record that ``step_id`` executed in this pipeline run."""
        if self._invalidated_through is None:
            self._invalidated_through = step_id
        else:
            self._invalidated_through = min(self._invalidated_through, step_id)
        logger.info(
            "Pipeline cascade: step %d executed; steps after %d will rerun",
            step_id,
            self._invalidated_through,
        )

    def should_skip(self, step_id: int, outputs_exist: bool) -> bool:
        """Return True when an existing-output skip is allowed for ``step_id``."""
        if not outputs_exist:
            return False
        if self._invalidated_through is not None and step_id > self._invalidated_through:
            logger.info(
                "Pipeline cascade: forcing step %d despite existing outputs "
                "(upstream step %d was rerun)",
                step_id,
                self._invalidated_through,
            )
            return False
        return True
