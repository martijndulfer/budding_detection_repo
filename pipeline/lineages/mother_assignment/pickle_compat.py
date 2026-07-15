"""Pickle import-path compatibility for pre-relocation mother_assignment bundles."""

from __future__ import annotations

import importlib
import pkgutil
import sys

_LEGACY_ROOT = "mother_assignment"
_REGISTERED = False


def register_legacy_mother_assignment_modules() -> None:
    """Map legacy ``mother_assignment.*`` names to ``pipeline.lineages.mother_assignment.*``."""
    global _REGISTERED
    if _REGISTERED:
        return

    pkg = importlib.import_module("pipeline.lineages.mother_assignment")
    new_root = pkg.__name__
    sys.modules.setdefault(_LEGACY_ROOT, pkg)

    prefix = f"{new_root}."
    legacy_prefix = f"{_LEGACY_ROOT}."
    for mod in pkgutil.walk_packages(pkg.__path__, prefix):
        legacy_name = legacy_prefix + mod.name[len(prefix) :]
        sys.modules.setdefault(legacy_name, importlib.import_module(mod.name))

    _REGISTERED = True


def load_model_bundle(bundle_path: str):
    """Load a mother-assignment model bundle, supporting legacy pickle module paths."""
    import joblib

    register_legacy_mother_assignment_modules()
    return joblib.load(bundle_path)
