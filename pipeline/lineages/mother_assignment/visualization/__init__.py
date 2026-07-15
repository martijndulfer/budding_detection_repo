"""Thesis-oriented animated feature overlays for mother-assignment events."""

__all__ = ["render_event_feature_movie"]


def __getattr__(name: str):
    if name == "render_event_feature_movie":
        from .event_feature_movies import render_event_feature_movie

        return render_event_feature_movie
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
