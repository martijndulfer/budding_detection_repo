"""Plots for split-track continuation predictions."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pipeline.experiments.crop_detail_threshold.self_supervised_track_reliability.track_split_prediction import (
    _endpoint_mask,
)


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_track_split_predictions(
    *,
    scored: pd.DataFrame,
    top_preds: pd.DataFrame,
    track_area: pd.DataFrame,
    regions: pd.DataFrame,
    masks_by_movie: dict[str, dict],
    model_name: str,
    out_dir: Path,
) -> None:
    out_dir = Path(out_dir)
    if scored.empty:
        return

    # --- Score components scatter ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes[0, 0].scatter(
        scored["area_ratio_successor_to_predecessor_death"],
        scored["split_continuation_probability"],
        c=scored["mask_shape_dice"],
        cmap="viridis",
        s=14,
        alpha=0.6,
    )
    axes[0, 0].set_xlabel("Successor birth area / predecessor death area")
    axes[0, 0].set_ylabel("Split continuation probability")
    axes[0, 0].set_title("Area ratio vs continuation score")
    axes[0, 0].axvline(1.0, color="gray", ls="--", lw=0.8)

    axes[0, 1].scatter(
        scored["mask_shape_dice"],
        scored["split_continuation_probability"],
        c=scored["handoff_dist_px"],
        cmap="coolwarm",
        s=14,
        alpha=0.6,
    )
    axes[0, 1].set_xlabel("Mask shape Dice (death → birth)")
    axes[0, 1].set_ylabel("Split continuation probability")
    axes[0, 1].set_title("Shape similarity vs continuation score")

    axes[1, 0].scatter(
        scored["handoff_dist_px"],
        scored["split_continuation_probability"],
        c=scored["gap_frames"],
        cmap="plasma",
        s=14,
        alpha=0.6,
    )
    axes[1, 0].set_xlabel("Handoff distance (px)")
    axes[1, 0].set_ylabel("Split continuation probability")
    axes[1, 0].set_title("Spatial handoff vs score")

    growth = scored["growth_vs_expected_at_handoff"].replace([np.inf, -np.inf], np.nan).dropna()
    if not growth.empty:
        axes[1, 1].hist(growth, bins=30, color="steelblue", alpha=0.85)
        axes[1, 1].axvline(1.0, color="crimson", ls="--", label="expected growth")
        axes[1, 1].set_xlabel("Successor birth / expected from predecessor growth")
        axes[1, 1].set_ylabel("Count")
        axes[1, 1].set_title("Growth relative to predecessor trajectory")
        axes[1, 1].legend(fontsize=8)

    fig.suptitle(f"Split-track continuation predictions — {model_name}", fontsize=12)
    fig.tight_layout()
    _save(fig, out_dir / "track_split_prediction_scatter.png")

    # --- Class counts ---
    if "predicted_handoff_class" in scored.columns:
        counts = scored["predicted_handoff_class"].value_counts()
        fig2, ax2 = plt.subplots(figsize=(8, 4))
        counts.plot(kind="barh", ax=ax2, color="steelblue")
        ax2.set_xlabel("Count")
        ax2.set_title("Predicted handoff classes")
        fig2.suptitle(model_name, fontsize=11)
        fig2.tight_layout()
        _save(fig2, out_dir / "track_split_handoff_classes.png")

    # --- Mask shape examples: high vs low continuation ---
    if not top_preds.empty:
        area_idx = track_area.set_index(["movie", "cell_id"])
        examples = []
        high = scored.nlargest(3, "split_continuation_probability")
        low = scored.loc[scored["split_continuation_probability"] < 0.3].nsmallest(3, "mask_shape_dice")
        examples.extend([(r, "high") for _, r in high.iterrows()])
        examples.extend([(r, "low") for _, r in low.iterrows()])

        n = len(examples)
        if n:
            fig3, axes3 = plt.subplots(n, 3, figsize=(9, 2.4 * n), squeeze=False)
            for i, (ex, tag) in enumerate(examples):
                movie = ex["movie"]
                masks = masks_by_movie[movie]
                pred_row = area_idx.loc[(movie, int(ex["predecessor_cell_id"]))]
                succ_row = area_idx.loc[(movie, int(ex["successor_cell_id"]))]
                if isinstance(pred_row, pd.DataFrame):
                    pred_row = pred_row.iloc[0]
                if isinstance(succ_row, pd.DataFrame):
                    succ_row = succ_row.iloc[0]
                dm = _endpoint_mask(pred_row, masks, endpoint="death")
                bm = _endpoint_mask(succ_row, masks, endpoint="birth")
                for j, (m, title) in enumerate(
                    [
                        (dm, f"Pred death (area={int(ex['predecessor_death_area'])})"),
                        (bm, f"Succ birth (area={int(ex['successor_birth_area'])})"),
                        (None, f"p={ex['split_continuation_probability']:.2f} dice={ex['mask_shape_dice']:.2f}"),
                    ]
                ):
                    ax = axes3[i, j]
                    if m is not None and m.any():
                        ax.imshow(m, cmap="Greens", origin="upper")
                    else:
                        ax.text(
                            0.5,
                            0.5,
                            f"{tag}\n{title}\narea ratio={ex['area_ratio_successor_to_predecessor_death']:.2f}",
                            ha="center",
                            va="center",
                            transform=ax.transAxes,
                            fontsize=9,
                        )
                    ax.set_title(title if i == 0 else "", fontsize=8)
                    ax.set_xticks([])
                    ax.set_yticks([])
            fig3.suptitle(f"Handoff mask pairs (high/low continuation examples) — {model_name}", fontsize=11)
            fig3.tight_layout()
            _save(fig3, out_dir / "track_split_mask_examples.png")
