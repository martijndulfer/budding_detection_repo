"""CLI shim for ``python -m pipeline.experiments.bud_detection_sweep``."""

from pipeline.experiments.bud_detection_sweep.run_sweep import main

if __name__ == "__main__":
    raise SystemExit(main())
