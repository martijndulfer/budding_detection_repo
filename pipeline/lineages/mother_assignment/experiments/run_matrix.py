"""Thin module wrapper exposing ``runner.main`` as a script entrypoint."""

from __future__ import annotations

from .runner import main

if __name__ == "__main__":
    main()
