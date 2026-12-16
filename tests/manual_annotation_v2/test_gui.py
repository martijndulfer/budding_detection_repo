"""GUI integration placeholders.

Interactive Napari+Qt drawing tests require a working display. On this CI/cloud
image they are explicitly marked NOT TESTED rather than mocked.
"""

from __future__ import annotations

import os

import pytest


pytestmark = pytest.mark.skipif(
    os.environ.get("MANUAL_ANNOTATION_GUI_TESTS", "").lower() not in {"1", "true", "yes"},
    reason=(
        "GUI integration NOT TESTED here. Set MANUAL_ANNOTATION_GUI_TESTS=1 on a "
        "desktop with Napari/Qt display to enable."
    ),
)


def test_napari_viewer_opens_and_draws_roi() -> None:
    pytest.fail("Enable MANUAL_ANNOTATION_GUI_TESTS to run real GUI checks")
