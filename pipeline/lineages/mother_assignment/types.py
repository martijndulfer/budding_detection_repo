"""Shared dataclasses describing mother-assignment runtime inputs."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MotherAssignmentInputs:
    """Pipeline inputs for a single movie mother-assignment run."""

    bud_regions_csv: str
    bud_masks_npz: str
    cell_regions_csv: str
    cell_masks_npz: str
    parent_events_csv: str
    image_movie_tif: str | None = None
    image_channel_index: int = 0
