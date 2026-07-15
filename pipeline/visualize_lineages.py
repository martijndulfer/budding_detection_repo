"""
Lineage and segmentation overlays on microscopy movies.

``create_lineage_overlay_2`` (used by ``track_lineages`` and ``visualize_lineages``)
tints mother cells, optional daughter cells, and bud masks. Coloring is stable per
Cellpose ``cell_id``: the first time a cell appears (as mother or daughter),
ordered by assignment ``t_birth`` then ``event_id``, it receives the palette key
``lineage_id`` from the mother's *first* budding event; buds and daughters for
that event share her key. If there is no mother, the bud uses the event's
``lineage_id`` and any daughter matches that bud key. Missing ``lineage_id`` in
the CSV is filled with ``event_id``. Cells use alpha_cell, buds use alpha_bud.

``create_lineage_event_timeline_overlay`` uses one distinct color per budding
``event_id``. A mother cell uses that event's color from its ``t_birth`` until
the next event where she is the parent (then switches). A daughter uses the
birth event's color until her first event as mother, then follows the mother
rule for subsequent buds.

Pass ``events_with_mother_and_daughter_only=True`` to the same function to restrict
coloring to budding events where both ``parent_cell_id`` and ``daughter_cell_id``
are assigned (same rendering as the full timeline, fewer events).

Frame indexing
--------------
Movies are indexed 0..T-1 in arrays. Pipeline region tables use **1-based**
frames by convention (frame 1 is the first image). These overlay functions
therefore map movie index ``t`` to the regions-table frame value:

    frame_val = t + frame_base_in_regions

Callers that use 0-based frame tables can pass ``frame_base_in_regions=0``.
"""

import os
import colorsys
import numpy as np
import pandas as pd
import imageio.v3 as iio
import tifffile as tiff
from pathlib import Path
from scipy.ndimage import binary_dilation


def normalize_detection_key(x):
    """Normalize detection id to NPZ key format (prefixed with ``d``)."""
    s = str(x)
    return s if s.startswith("d") else f"d{s}"


def _resolve_path_like(path_value: str | Path) -> Path:
    """Expand env/home markers and return a concrete ``Path``."""
    return Path(os.path.expandvars(os.path.expanduser(str(path_value))))


def _coerce_parent_cell_id_column(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize assignment schema to always expose parent_cell_id."""
    out = df.copy()
    if "parent_cell_id" not in out.columns:
        if "mother_cell_id" in out.columns:
            out["parent_cell_id"] = out["mother_cell_id"]
        elif "lineage_parent_cell_id" in out.columns:
            out["parent_cell_id"] = out["lineage_parent_cell_id"]
        else:
            out["parent_cell_id"] = np.nan
    return out


def load_masks_by_detection(npz_path):
    """Load NPZ masks keyed by detection id into a plain dict."""
    data = np.load(npz_path, allow_pickle=True)
    print(f"{npz_path} keys: {data.files[:10]} ... total={len(data.files)}")
    return {k: data[k] for k in data.files}


def crop_to_bool_mask(arr, label=None):
    """Convert crop array into boolean mask, optionally selecting one integer label."""
    vals = np.unique(arr)

    if set(vals.tolist()).issubset({0, 1}):
        return arr.astype(bool)

    if label is None:
        return arr > 0

    return arr == label





def _load_movie(
    input_images: str | Path | np.ndarray,
    channel_index: int = 0,
) -> np.ndarray:
    """Load movie and coerce to shape (T, H, W)."""
    if isinstance(input_images, (str, Path)):
        input_path = _resolve_path_like(input_images)


        if input_path.is_file():
            arr = tiff.imread(input_path)
        else:
            tiff_files = sorted(input_path.glob("*.tif")) + sorted(input_path.glob("*.tiff"))
            if not tiff_files:
                raise ValueError(f"No TIFF files found in {input_path}")
            arr = np.stack([tiff.imread(f) for f in tiff_files], axis=0)
    else:
        arr = np.asarray(input_images)


    if arr.ndim == 2:
        # Single image -> single-frame movie
        arr = arr[np.newaxis, ...]

    elif arr.ndim == 3:
        # Already (T,H,W)
        pass

    elif arr.ndim == 4:
        # Accept:
        # (T,C,H,W)
        # (C,T,H,W)
        # (T,H,W,C)
        if arr.shape[1] <= 4:
            # likely (T,C,H,W)
            arr = arr[:, channel_index, :, :]
        elif arr.shape[0] <= 4:
            # likely (C,T,H,W)
            arr = arr[channel_index, :, :, :]
        elif arr.shape[-1] <= 4:
            # likely (T,H,W,C)
            arr = arr[..., channel_index]
        else:
            raise ValueError(f"Cannot infer axes from shape {arr.shape}")

    else:
        raise ValueError(f"Expected 2D, 3D, or 4D input, got shape {arr.shape}")

    return arr.astype(np.float32)


def to_rgb_frame(frame):
    """
    Convert grayscale or RGB frame to uint8 RGB.
    """
    frame = np.asarray(frame)

    if frame.ndim == 2:
        f = frame.astype(np.float32)
        if f.max() > f.min():
            f = (f - f.min()) / (f.max() - f.min())
        else:
            f = np.zeros_like(f)
        rgb = np.stack([f, f, f], axis=-1)
        return (255 * rgb).astype(np.uint8)

    if frame.ndim == 3 and frame.shape[-1] == 3:
        if frame.dtype == np.uint8:
            return frame
        f = frame.astype(np.float32)
        if f.max() > 1.0:
            if f.max() > f.min():
                f = (f - f.min()) / (f.max() - f.min())
            else:
                f = np.zeros_like(f)
        return (255 * f).clip(0, 255).astype(np.uint8)

    raise ValueError(f"Unsupported frame shape: {frame.shape}")


def deterministic_color(i, n=64):
    """
    Generate distinct RGB colors.
    """
    hue = (i * 0.61803398875) % 1.0
    sat = 0.85
    val = 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
    return (int(r * 255), int(g * 255), int(b * 255))


def infer_canvas_shape(movie, bud_df, cell_df):
    """Infer output canvas size from movie and CSV extents with safe fallbacks."""
    h_movie = movie.shape[1]
    w_movie = movie.shape[2]

    # Robustly infer canvas size from CSVs, but fall back to movie shape
    # when tables are empty or contain only NaNs (common when no buds/cells
    # survive filtering).
    def _safe_max(series):
        try:
            v = pd.to_numeric(series, errors="coerce").max()
        except Exception:
            return None
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return None
        return float(v)

    h_bud = _safe_max(bud_df["y1"]) if "y1" in bud_df.columns else None
    h_cell = _safe_max(cell_df["y1"]) if "y1" in cell_df.columns else None
    w_bud = _safe_max(bud_df["x1"]) if "x1" in bud_df.columns else None
    w_cell = _safe_max(cell_df["x1"]) if "x1" in cell_df.columns else None

    h_candidates = [v for v in [h_bud, h_cell] if v is not None]
    w_candidates = [v for v in [w_bud, w_cell] if v is not None]

    h_csv = int(max(h_candidates)) if h_candidates else h_movie
    w_csv = int(max(w_candidates)) if w_candidates else w_movie

    H = max(h_movie, h_csv)
    W = max(w_movie, w_csv)
    return H, W


def build_crop_mask_cache(df, masks_raw):
    """
    Build a cache of cropped boolean masks and bbox metadata keyed by frame/key.
    """
    cache = {}
    for _, row in df.iterrows():
        key = row["mask_key"]
        if key not in masks_raw:
            continue

        arr = masks_raw[key]
        label = int(row["label"])
        crop_mask = crop_to_bool_mask(arr, label)

        if crop_mask.sum() == 0:
            continue

        y0, y1, x0, x1 = map(int, [row["y0"], row["y1"], row["x0"], row["x1"]])

        h = y1 - y0
        w = x1 - x0

        if crop_mask.shape != (h, w):
            if crop_mask.shape == (h + 1, w + 1):
                y1 = y0 + crop_mask.shape[0]
                x1 = x0 + crop_mask.shape[1]
            else:
                continue

        cache_key = (int(row["frame"]), key)
        cache[cache_key] = {
            "mask": crop_mask.astype(bool),
            "y0": y0, "y1": y1,
            "x0": x0, "x1": x1,
        }
    return cache

def alpha_blend_mask_inplace(rgb, mask, color, alpha=0.35):
    """
    In-place blend on a cropped RGB patch.
    """
    if not mask.any():
        return

    color_arr = np.array(color, dtype=np.float32)
    region = rgb[mask].astype(np.float32)
    rgb[mask] = ((1 - alpha) * region + alpha * color_arr).clip(0, 255).astype(np.uint8)


def draw_mask_outline_inplace(rgb, mask, color, thickness=1):
    """
    In-place outline on a cropped RGB patch.
    """
    if not mask.any():
        return

    if thickness < 1:
        thickness = 1

    dil = binary_dilation(mask, iterations=thickness)
    edge = dil ^ mask
    rgb[edge] = np.array(color, dtype=np.uint8)

def apply_crop_overlay(rgb, crop_info, color, alpha, outline_thickness):
    """Blend and outline one cropped boolean mask onto an RGB frame in-place."""
    y0, y1 = crop_info["y0"], crop_info["y1"]
    x0, x1 = crop_info["x0"], crop_info["x1"]
    crop_mask = crop_info["mask"]

    yy1 = min(y0 + crop_mask.shape[0], rgb.shape[0])
    xx1 = min(x0 + crop_mask.shape[1], rgb.shape[1])

    crop_h = yy1 - y0
    crop_w = xx1 - x0

    if crop_h <= 0 or crop_w <= 0:
        return

    patch = rgb[y0:yy1, x0:xx1]
    mask = crop_mask[:crop_h, :crop_w]

    alpha_blend_mask_inplace(patch, mask, color, alpha=alpha)
    draw_mask_outline_inplace(patch, mask, color, thickness=outline_thickness)


def build_frame_track_lookup(df, track_id_col):
    """
    Build nested lookup mapping ``lookup[frame][track_id] = row``.
    """
    out = {}
    for _, r in df.iterrows():
        frame = int(r["frame"])
        tid = int(r[track_id_col])
        out.setdefault(frame, {})[tid] = r
    return out


def create_lineage_overlay_2(
    movie_path,
    bud_regions_csv,
    bud_masks_npz,
    cell_regions_csv,
    cell_masks_npz,
    bud_parent_csv,
    output_path="lineage_overlay.mp4",
    fps=10,
    alpha_cell=0.22,
    alpha_bud=0.45,
    outline_thickness=1,
    frame_base_in_regions: int = 1,
):
    """
    Render movie frames with semi-transparent mother, optional daughter, and bud outlines.

    Reads ``bud_parent_assignments.csv`` (event_id, lineage_id,
    parent_cell_id, optional daughter_cell_id, t_birth).

    Palette keys are chosen in chronological order so each cell keeps one color.
    Buds match the mother when present; otherwise the bud's key is the event
    ``lineage_id``, and daughters use that same key (see module docstring).

    Args:
        frame_base_in_regions: Base for ``frame`` values in the regions CSVs.
            Pipeline default is 1 (first frame is 1). Use 0 if your CSVs are 0-based.
    """
    print("Loading movie...")
    movie = _load_movie(movie_path)
    T, H, W = movie.shape

    print("Loading tables...")
    bud_df = pd.read_csv(_resolve_path_like(bud_regions_csv)).copy()
    cell_df = pd.read_csv(_resolve_path_like(cell_regions_csv)).copy()
    lineage_df = pd.read_csv(_resolve_path_like(bud_parent_csv)).copy()
    lineage_df = _coerce_parent_cell_id_column(lineage_df)

    print("Loading masks...")
    bud_masks_raw = load_masks_by_detection(_resolve_path_like(bud_masks_npz))
    cell_masks_raw = load_masks_by_detection(_resolve_path_like(cell_masks_npz))

    bud_df["mask_key"] = bud_df["detection_id"].map(normalize_detection_key)
    cell_df["mask_key"] = cell_df["detection_id"].map(normalize_detection_key)

    # normalize lineage assignment columns
    lineage_df["event_id"] = pd.to_numeric(lineage_df["event_id"], errors="coerce")
    if "lineage_id" in lineage_df.columns:
        lineage_df["lineage_id"] = pd.to_numeric(lineage_df["lineage_id"], errors="coerce")
    else:
        lineage_df["lineage_id"] = np.nan
    # When lineage_id is omitted, use event_id (one track = one lineage key).
    lineage_df["lineage_id"] = lineage_df["lineage_id"].fillna(lineage_df["event_id"])
    lineage_df["parent_cell_id"] = pd.to_numeric(lineage_df.get("parent_cell_id"), errors="coerce")

    if "daughter_cell_id" in lineage_df.columns:
        lineage_df["daughter_cell_id"] = pd.to_numeric(lineage_df["daughter_cell_id"], errors="coerce")
    else:
        lineage_df["daughter_cell_id"] = np.nan

    lineage_df = lineage_df.dropna(subset=["event_id", "lineage_id"]).copy()
    lineage_df["event_id"] = lineage_df["event_id"].astype(int)
    lineage_df["lineage_id"] = lineage_df["lineage_id"].astype(int)

    if lineage_df["parent_cell_id"].notna().any():
        lineage_df.loc[lineage_df["parent_cell_id"].notna(), "parent_cell_id"] = (
            lineage_df.loc[lineage_df["parent_cell_id"].notna(), "parent_cell_id"].astype(int)
        )

    if lineage_df["daughter_cell_id"].notna().any():
        lineage_df.loc[lineage_df["daughter_cell_id"].notna(), "daughter_cell_id"] = (
            lineage_df.loc[lineage_df["daughter_cell_id"].notna(), "daughter_cell_id"].astype(int)
        )

    print(f"Assigned lineage rows: {len(lineage_df)}")

    # ------------------------------------------------------------------
    # Palette keys (stable colors):
    # - Each cell_id gets at most one key, set the first time it appears as
    #   mother or daughter (chronological by t_birth).
    # - A mother's key is the lineage_id of her *first* budding event.
    # - With a mother: daughters and the bud use that mother's key for the event.
    # - Without a mother: bud uses this row's lineage_id; daughters use the same
    #   key as that bud.
    # ------------------------------------------------------------------
    if "t_birth" in lineage_df.columns:
        _tb = pd.to_numeric(lineage_df["t_birth"], errors="coerce").fillna(0)
    else:
        _tb = pd.Series(0, index=lineage_df.index, dtype=float)

    ordered = lineage_df.assign(_t_birth_sort=_tb).sort_values(
        ["_t_birth_sort", "event_id"], kind="mergesort"
    )

    cell_to_palette_key = {}
    event_to_palette_key = {}

    for _, row in ordered.iterrows():
        eid = int(row["event_id"])
        lid = int(row["lineage_id"])
        pid = row["parent_cell_id"]
        did = row["daughter_cell_id"]

        if pd.notna(pid):
            pid = int(pid)
            if pid not in cell_to_palette_key:
                cell_to_palette_key[pid] = lid
            mother_key = cell_to_palette_key[pid]
            if eid not in event_to_palette_key:
                event_to_palette_key[eid] = mother_key
            if pd.notna(did):
                did = int(did)
                if did not in cell_to_palette_key:
                    cell_to_palette_key[did] = mother_key
        else:
            if eid not in event_to_palette_key:
                event_to_palette_key[eid] = lid
            bud_key = event_to_palette_key[eid]
            if pd.notna(did):
                did = int(did)
                if did not in cell_to_palette_key:
                    cell_to_palette_key[did] = bud_key

    palette_keys = sorted(
        set(cell_to_palette_key.values()) | set(event_to_palette_key.values())
    )
    palette_key_to_color = {
        k: deterministic_color(i) for i, k in enumerate(palette_keys)
    }

    # ------------------------------------------------------------------
    # Restrict tables to lineage-associated buds/cells
    # ------------------------------------------------------------------
    valid_event_ids = set(event_to_palette_key.keys())
    valid_cell_ids = set(cell_to_palette_key.keys())

    bud_df = bud_df[bud_df["event_id"].isin(valid_event_ids)].copy()
    cell_df = cell_df[cell_df["cell_id"].isin(valid_cell_ids)].copy()

    print(f"Tracked bud events: {len(valid_event_ids)}")
    print(f"Tracked cell ids (mothers+daughters): {len(valid_cell_ids)}")

    # Faster lookups by frame
    bud_lookup_by_frame = build_frame_track_lookup(bud_df, "event_id")
    cell_lookup_by_frame = build_frame_track_lookup(cell_df, "cell_id")

    # Cache processed crop masks once
    print("Building crop-mask caches...")
    bud_crop_cache = build_crop_mask_cache(bud_df, bud_masks_raw)
    cell_crop_cache = build_crop_mask_cache(cell_df, cell_masks_raw)

    H, W = infer_canvas_shape(movie, bud_df, cell_df)
    T = movie.shape[0]

    frames_out = []

    print("Rendering overlay...")
    for t in range(T):
        rgb = to_rgb_frame(movie[t])

        if rgb.shape[0] != H or rgb.shape[1] != W:
            padded = np.zeros((H, W, 3), dtype=np.uint8)
            hh = min(H, rgb.shape[0])
            ww = min(W, rgb.shape[1])
            padded[:hh, :ww] = rgb[:hh, :ww]
            rgb = padded

        frame_val = int(t) + int(frame_base_in_regions)
        bud_rows = bud_lookup_by_frame.get(frame_val, {})
        cell_rows = cell_lookup_by_frame.get(frame_val, {})

        # Draw cells first (mothers + daughters), then buds on top
        if bud_rows or cell_rows:
            for cell_id, cell_row in cell_rows.items():
                palette_key = cell_to_palette_key.get(cell_id)
                if palette_key is None:
                    continue

                color = palette_key_to_color[palette_key]
                crop_info = cell_crop_cache.get((int(cell_row["frame"]), cell_row["mask_key"]))
                if crop_info is not None:
                    apply_crop_overlay(
                        rgb,
                        crop_info,
                        color,
                        alpha=alpha_cell,
                        outline_thickness=outline_thickness,
                    )

            for event_id, bud_row in bud_rows.items():
                palette_key = event_to_palette_key.get(event_id)
                if palette_key is None:
                    continue

                color = palette_key_to_color[palette_key]
                crop_info = bud_crop_cache.get((int(bud_row["frame"]), bud_row["mask_key"]))
                if crop_info is not None:
                    apply_crop_overlay(
                        rgb,
                        crop_info,
                        color,
                        alpha=alpha_bud,
                        outline_thickness=outline_thickness,
                    )

        frames_out.append(rgb)

        if (t + 1) % 25 == 0 or (t + 1) == T:
            print(f"Rendered {t + 1}/{T} frames")

    frames_out = np.stack(frames_out, axis=0)

    print(f"Writing output: {output_path}")
    ext = os.path.splitext(output_path)[1].lower()

    if ext in [".mp4", ".avi", ".mov"]:
        iio.imwrite(output_path, frames_out, fps=fps)
    elif ext in [".tif", ".tiff"]:
        iio.imwrite(output_path, frames_out)
    else:
        raise ValueError(f"Unsupported output format: {ext}")

    print("Done.")


def _normalize_lineage_assignments_table(lineage_df: pd.DataFrame) -> pd.DataFrame:
    """Shared column coercion for assignment CSVs (same as overlay_2)."""
    lineage_df = lineage_df.copy()
    lineage_df["event_id"] = pd.to_numeric(lineage_df["event_id"], errors="coerce")
    if "lineage_id" in lineage_df.columns:
        lineage_df["lineage_id"] = pd.to_numeric(lineage_df["lineage_id"], errors="coerce")
    else:
        lineage_df["lineage_id"] = np.nan
    lineage_df["lineage_id"] = lineage_df["lineage_id"].fillna(lineage_df["event_id"])
    lineage_df["parent_cell_id"] = pd.to_numeric(lineage_df.get("parent_cell_id"), errors="coerce")
    if "daughter_cell_id" in lineage_df.columns:
        lineage_df["daughter_cell_id"] = pd.to_numeric(lineage_df["daughter_cell_id"], errors="coerce")
    else:
        lineage_df["daughter_cell_id"] = np.nan
    lineage_df = lineage_df.dropna(subset=["event_id", "lineage_id"]).copy()
    lineage_df["event_id"] = lineage_df["event_id"].astype(int)
    lineage_df["lineage_id"] = lineage_df["lineage_id"].astype(int)
    if lineage_df["parent_cell_id"].notna().any():
        lineage_df.loc[lineage_df["parent_cell_id"].notna(), "parent_cell_id"] = (
            lineage_df.loc[lineage_df["parent_cell_id"].notna(), "parent_cell_id"].astype(int)
        )
    if lineage_df["daughter_cell_id"].notna().any():
        lineage_df.loc[lineage_df["daughter_cell_id"].notna(), "daughter_cell_id"] = (
            lineage_df.loc[lineage_df["daughter_cell_id"].notna(), "daughter_cell_id"].astype(int)
        )
    if "t_birth" in lineage_df.columns:
        lineage_df["t_birth"] = pd.to_numeric(lineage_df["t_birth"], errors="coerce").fillna(0).astype(int)
    else:
        lineage_df["t_birth"] = 0
    if "daughter_first_frame" in lineage_df.columns:
        lineage_df["daughter_first_frame"] = pd.to_numeric(
            lineage_df["daughter_first_frame"], errors="coerce"
        )
    else:
        lineage_df["daughter_first_frame"] = np.nan
    return lineage_df


def _color_from_intervals(
    t: int,
    intervals: list[tuple[int, int, int]],
    event_to_color: dict,
):
    """Return RGB if t in [t0, t1) for any interval (t0, t1, event_id)."""
    for t0, t1, eid in intervals:
        if t0 <= t < t1:
            return event_to_color[eid]
    return None


def build_event_timeline_schedules(lineage_df: pd.DataFrame, frame_cap: int):
    """
    Build per-cell time intervals for mother-role and daughter-role coloring.

    Returns:
        event_to_color: event_id -> RGB
        mother_intervals: cell_id -> list of (t0, t1, event_id), t1 exclusive
        daughter_intervals: cell_id -> list of (t0, t1, event_id)
    """
    _LARGE = max(frame_cap + 1, 10**9)
    event_ids = sorted(lineage_df["event_id"].unique())
    event_to_color = {eid: deterministic_color(i) for i, eid in enumerate(event_ids)}

    # Mother: successive budding events as parent
    mother_rows = lineage_df[lineage_df["parent_cell_id"].notna()].copy()
    mother_intervals: dict[int, list[tuple[int, int, int]]] = {}
    for mid, grp in mother_rows.groupby("parent_cell_id"):
        mid = int(mid)
        grp = grp.sort_values(["t_birth", "event_id"], kind="mergesort")
        tbs = grp["t_birth"].astype(int).tolist()
        eids = grp["event_id"].astype(int).tolist()
        iv = []
        for i in range(len(tbs)):
            t0 = int(tbs[i])
            t1 = int(tbs[i + 1]) if i + 1 < len(tbs) else _LARGE
            iv.append((t0, t1, int(eids[i])))
        mother_intervals[mid] = iv

    # Daughter: birth-event color until first time this cell is a mother
    daughter_intervals: dict[int, list[tuple[int, int, int]]] = {}
    drows = lineage_df[lineage_df["daughter_cell_id"].notna()].copy()
    for did, grp in drows.groupby("daughter_cell_id"):
        did = int(did)
        grp = grp.sort_values(["t_birth", "event_id"], kind="mergesort")
        row = grp.iloc[0]
        eid = int(row["event_id"])
        tb = int(row["t_birth"])
        dff = row["daughter_first_frame"]
        if pd.notna(dff):
            t_start = int(max(tb, int(dff)))
        else:
            t_start = tb
        if did in mother_intervals and mother_intervals[did]:
            t_first_mother = mother_intervals[did][0][0]
        else:
            t_first_mother = _LARGE
        if t_start < t_first_mother:
            daughter_intervals[did] = [(t_start, t_first_mother, eid)]

    return event_to_color, mother_intervals, daughter_intervals


def create_lineage_event_timeline_overlay(
    movie_path,
    bud_regions_csv,
    bud_masks_npz,
    cell_regions_csv,
    cell_masks_npz,
    bud_parent_csv,
    output_path="lineage_event_timeline_overlay.tif",
    fps=10,
    alpha_cell=0.22,
    alpha_bud=0.45,
    outline_thickness=1,
    events_with_mother_and_daughter_only: bool = False,
    frame_base_in_regions: int = 1,
):
    """
    Render a per-event timeline overlay using one RGB color per ``event_id``.

    Mother cells switch color at each new bud
    event they parent; daughters match their birth event until they first appear
    as a mother.

    When ``events_with_mother_and_daughter_only`` is True, only rows with both
    ``parent_cell_id`` and ``daughter_cell_id`` non-null are used for schedules
    and bud filtering (events missing either assignment are omitted).

    Bud-growth direction arrows are intentionally not rendered; this overlay
    only visualizes lineage assignments.

    Args:
        frame_base_in_regions: Base for ``frame`` values in the regions CSVs.
            Pipeline default is 1 (first frame is 1). Use 0 if your CSVs are 0-based.
    """
    print("Loading movie (event timeline overlay)...")
    movie = _load_movie(movie_path)
    T = movie.shape[0]

    print("Loading tables...")
    bud_df = pd.read_csv(_resolve_path_like(bud_regions_csv)).copy()
    cell_df = pd.read_csv(_resolve_path_like(cell_regions_csv)).copy()
    lineage_df = pd.read_csv(_resolve_path_like(bud_parent_csv)).copy()
    lineage_df = _coerce_parent_cell_id_column(lineage_df)

    print("Loading masks...")
    bud_masks_raw = load_masks_by_detection(_resolve_path_like(bud_masks_npz))
    cell_masks_raw = load_masks_by_detection(_resolve_path_like(cell_masks_npz))

    bud_df["mask_key"] = bud_df["detection_id"].map(normalize_detection_key)
    cell_df["mask_key"] = cell_df["detection_id"].map(normalize_detection_key)

    lineage_df = _normalize_lineage_assignments_table(lineage_df)
    if events_with_mother_and_daughter_only:
        n_before = len(lineage_df)
        lineage_df = lineage_df[
            lineage_df["parent_cell_id"].notna() & lineage_df["daughter_cell_id"].notna()
        ].copy()
        print(
            f"Mother+daughter-only filter: {n_before} -> {len(lineage_df)} assignment rows"
        )
        if lineage_df.empty:
            print(
                "Warning: no events with both parent_cell_id and daughter_cell_id; "
                "timeline will have no colored buds/cells from assignments."
            )

    print(f"Event timeline overlay: {len(lineage_df)} assignment rows")

    event_to_color, mother_intervals, daughter_intervals = build_event_timeline_schedules(
        lineage_df, frame_cap=T
    )

    valid_event_ids = set(lineage_df["event_id"].unique())
    valid_cell_ids = set(mother_intervals.keys()) | set(daughter_intervals.keys())

    bud_df = bud_df[bud_df["event_id"].isin(valid_event_ids)].copy()
    cell_df = cell_df[cell_df["cell_id"].isin(valid_cell_ids)].copy()

    bud_lookup_by_frame = build_frame_track_lookup(bud_df, "event_id")
    cell_lookup_by_frame = build_frame_track_lookup(cell_df, "cell_id")

    print("Building crop-mask caches (event timeline)...")
    bud_crop_cache = build_crop_mask_cache(bud_df, bud_masks_raw)
    cell_crop_cache = build_crop_mask_cache(cell_df, cell_masks_raw)

    H, W = infer_canvas_shape(movie, bud_df, cell_df)

    frames_out = []
    print("Rendering event timeline overlay...")
    for t in range(T):
        rgb = to_rgb_frame(movie[t])

        if rgb.shape[0] != H or rgb.shape[1] != W:
            padded = np.zeros((H, W, 3), dtype=np.uint8)
            hh = min(H, rgb.shape[0])
            ww = min(W, rgb.shape[1])
            padded[:hh, :ww] = rgb[:hh, :ww]
            rgb = padded

        frame_val = int(t) + int(frame_base_in_regions)
        bud_rows = bud_lookup_by_frame.get(frame_val, {})
        cell_rows = cell_lookup_by_frame.get(frame_val, {})

        if bud_rows or cell_rows:
            for cell_id, cell_row in cell_rows.items():
                color = None
                if cell_id in mother_intervals:
                    color = _color_from_intervals(
                        t, mother_intervals[cell_id], event_to_color
                    )
                if color is None and cell_id in daughter_intervals:
                    color = _color_from_intervals(
                        t, daughter_intervals[cell_id], event_to_color
                    )
                if color is None:
                    continue
                crop_info = cell_crop_cache.get((int(cell_row["frame"]), cell_row["mask_key"]))
                if crop_info is not None:
                    apply_crop_overlay(
                        rgb,
                        crop_info,
                        color,
                        alpha=alpha_cell,
                        outline_thickness=outline_thickness,
                    )

            for event_id, bud_row in bud_rows.items():
                eid = int(event_id)
                if eid not in event_to_color:
                    continue
                color = event_to_color[eid]
                crop_info = bud_crop_cache.get((int(bud_row["frame"]), bud_row["mask_key"]))
                if crop_info is not None:
                    apply_crop_overlay(
                        rgb,
                        crop_info,
                        color,
                        alpha=alpha_bud,
                        outline_thickness=outline_thickness,
                    )

        frames_out.append(rgb)

        if (t + 1) % 25 == 0 or (t + 1) == T:
            print(f"Rendered {t + 1}/{T} frames")

    frames_out = np.stack(frames_out, axis=0)

    label = "mother+daughter events only" if events_with_mother_and_daughter_only else "all events"
    print(f"Writing event timeline overlay ({label}): {output_path}")
    ext = os.path.splitext(output_path)[1].lower()
    if ext in [".mp4", ".avi", ".mov"]:
        iio.imwrite(output_path, frames_out, fps=fps)
    elif ext in [".tif", ".tiff"]:
        iio.imwrite(output_path, frames_out)
    else:
        raise ValueError(f"Unsupported output format: {ext}")

    print(f"Done (event timeline, {label}).")


if __name__ == "__main__":
    for i in range(1, 4):
        create_lineage_overlay_2(
            movie_path=f"manual annotation/mov{i}/mov{i}.tif",
            bud_regions_csv=f"TAP/mov{i}/regions.csv",
            bud_masks_npz=f"TAP/mov{i}/bud_detection_masks.npz",
            cell_regions_csv=f"segmentation/mov{i}/regions.csv",
            cell_masks_npz=f"segmentation/mov{i}/mov{i}_cellpose_masks.npz",
            bud_parent_csv=f"segmentation/mov{i}/bud_parent_assignments.csv",
            output_path=f"segmentation/mov{i}/lineage_overlay.tif",
            fps=10,
            alpha_cell=0.20,
            alpha_bud=0.45,
            outline_thickness=1,
        )