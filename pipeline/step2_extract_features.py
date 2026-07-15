"""TArrow (TAP) embedding extraction for budding detection.

Loads a trained :class:`tarrow.models.TimeArrowNet`, runs frame-wise inference,
and writes dense feature tensors for downstream budding-region preprocessing
(:mod:`pipeline.step3_preprocess_features`). Outputs are typically stored under the
experiment ``features/`` directory as ``extracted_features.npz`` (float32 array
``features`` with shape ``(T, C, H, W)``) and an ImageJ-friendly
``extracted_features.tif`` (uint16, axes TCYX).

Input movies may be a single multi-page TIFF or a directory of TIFF files.
Multi-channel stacks use **channel 0** (e.g. brightfield), matching training.
"""

import sys
import logging
from pathlib import Path

import numpy as np
import torch
from tifffile import imread, memmap
from skimage.transform import resize as sk_resize
from tqdm import tqdm

# Add external tarrow to path
TARROW_PATH = Path(__file__).parent.parent / "external" / "tarrow"
sys.path.insert(0, str(TARROW_PATH))

from tarrow.models import TimeArrowNet  # noqa: E402 # type: ignore
from tarrow.utils import normalize  # noqa: E402 # type: ignore

from .config import set_random_seeds  # noqa: E402
from .timing import timed_block  # noqa: E402

logger = logging.getLogger(__name__)


def extract_tarrow_features(
    model: TimeArrowNet,
    input_path: str | Path,
    output_path: str | Path | None = None,
    feature_layer: int = 0,
    batch_size: int = 1,
    resize_shape: tuple[int, int] | None = None,
    device: str = "cpu",
    seed: int = 42,
) -> np.ndarray:
    """Run TimeArrowNet embeddings on every frame of a time-lapse.

    Features come from :meth:`TimeArrowNet.embedding` (no Grad-CAM). Inference uses
    one frame at a time to limit RAM; ``batch_size`` is kept for API compatibility
    but does not enable batched inference yet.

    Parameters
    ----------
    model:
        Loaded ``TimeArrowNet``.
    input_path:
        Single multi-page TIFF or a directory of ``*.tif`` / ``*.tiff`` slices.
    output_path:
        If set, writes ``extracted_features.npz`` and ``extracted_features.tif``
        under this directory.
    feature_layer:
        Passed as ``embedding(..., layer=feature_layer)``; ``0`` is the default head.
    batch_size:
        Reserved for future batched inference (unused).
    resize_shape:
        Optional ``(H, W)`` resize before normalization.
    device:
        Torch device, for example ``"cuda:0"`` or ``"cpu"``.
    seed:
        Passed to :func:`pipeline.config.set_random_seeds`.

    Returns
    -------
    numpy.ndarray
        Float array of shape ``(T, C, H, W)``.

    Raises
    ------
    FileNotFoundError
        If ``input_path`` does not exist.
    ValueError
        If a directory contains no TIFFs or the volume rank is not 3D or 4D.
    """

    # Set random seeds
    set_random_seeds(seed)
    
    model.eval()  # type: ignore
    model.to(device)  # type: ignore

    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input path not found: {input_path}")

    with timed_block("Step 2: load input movie", log=logger):
        logger.info(f"Loading data from {input_path} (using memory-mapped access)")

        if input_path.is_file():
            images = memmap(input_path, mode='r')
            logger.info(f"Memory-mapped images with shape: {images.shape}")
        else:
            tiff_files = sorted(input_path.glob("*.tif")) + sorted(input_path.glob("*.tiff"))
            if not tiff_files:
                raise ValueError(f"No TIFF files found in {input_path}")
            images = np.stack([imread(f) for f in tiff_files])
            logger.info(f"Loaded images with shape: {images.shape}")

        if images.ndim == 3:
            logger.info(f"Single-channel input detected: {images.shape} -> adding channel dimension")
            images = images[:, np.newaxis, :, :]
        elif images.ndim == 4:
            logger.info(f"Multi-channel input detected: {images.shape}")
            logger.info("Selecting first channel (brightfield) for feature extraction")
            images = images[:, 0, :, :]
            logger.info(f"After channel selection: {images.shape}")
            images = images[:, np.newaxis, :, :]
        else:
            raise ValueError(
                f"Unexpected image shape: {images.shape}. Expected 3D (T, H, W) or 4D (T, C, H, W)"
            )

        logger.info(f"Reshaped to: {images.shape}")

    with timed_block("Step 2: probe output feature shape", log=logger):
        logger.info("Determining output feature dimensions...")
        with torch.no_grad():
            first_frame = images[0:1]

            if resize_shape is not None:
                resized = sk_resize(
                    first_frame[0],
                    (first_frame.shape[1], resize_shape[0], resize_shape[1]),
                    anti_aliasing=True,
                    preserve_range=True
                )
            else:
                resized = first_frame[0]

            norm_frame = normalize(resized.astype(np.float32), clip=True)
            test_frame = torch.from_numpy(norm_frame[np.newaxis, :]).float().to(device)
            test_frame = test_frame.unsqueeze(1)

            test_feats = model.embedding(test_frame, layer=feature_layer)  # type: ignore
            test_feats = test_feats.squeeze(1).cpu().numpy()
            feature_shape = test_feats.shape[1:]

            del test_frame, test_feats, norm_frame, resized, first_frame
            if device != "cpu":
                torch.cuda.empty_cache()

    num_frames = len(images)
    logger.info(f"Feature shape per frame: {feature_shape}")
    logger.info(f"Total output shape: ({num_frames}, {feature_shape[0]}, {feature_shape[1]}, {feature_shape[2]})")

    if output_path is not None:
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        features_memmap_path = output_path / "extracted_features_temp.dat"
        features = np.memmap(
            features_memmap_path,
            dtype=np.float32,
            mode='w+',
            shape=(num_frames, *feature_shape)
        )
        logger.info(f"Created memory-mapped array at {features_memmap_path}")
    else:
        features = np.zeros((num_frames, *feature_shape), dtype=np.float32)
        logger.info("WARNING: No output path provided. Storing all features in RAM.")

    with timed_block(f"Step 2: extract features ({num_frames} frames)", log=logger):
        logger.info(
            f"Extracting features from {num_frames} frames (batch_size=1 for minimal memory usage)..."
        )
        if resize_shape is not None:
            logger.info(f"Resizing frames on-the-fly to {resize_shape}")

        with torch.no_grad():
            for i in tqdm(range(num_frames), desc="Extracting features"):
                frame = images[i:i+1]

                if resize_shape is not None:
                    resized = sk_resize(
                        frame[0],
                        (frame.shape[1], resize_shape[0], resize_shape[1]),
                        anti_aliasing=True,
                        preserve_range=True
                    )
                else:
                    resized = frame[0]

                norm_frame = normalize(resized.astype(np.float32), clip=True)

                batch_frame = torch.from_numpy(norm_frame[np.newaxis, :]).float().to(device)
                batch_frame = batch_frame.unsqueeze(1)

                feats = model.embedding(batch_frame, layer=feature_layer)  # type: ignore
                feats = feats.squeeze(1).cpu().numpy()

                features[i] = feats[0]

                del batch_frame, norm_frame, resized, frame, feats
                if device != "cpu":
                    torch.cuda.empty_cache()

    logger.info(f"Extracted features with shape: {features.shape}")
    logger.info(f"Feature memory usage: {features.nbytes / 1024**3:.2f} GB")

    if output_path is not None:
        with timed_block("Step 2: save extracted features", log=logger):
            logger.info(f"Saving features to {output_path}")

            if isinstance(features, np.memmap):
                features.flush()

            npz_path = output_path / "extracted_features.npz"
            np.savez_compressed(
                npz_path,
                features=features.astype(np.float32),
                frame_indices=np.arange(num_frames),
                source_path=str(input_path.resolve())
            )
            logger.info(f"Saved features to {npz_path} ({npz_path.stat().st_size / 1024**3:.2f} GB)")

            tif_path = output_path / "extracted_features.tif"
            logger.info(f"Creating TIFF for ImageJ visualization: {tif_path}")
            logger.info("Converting to uint16 for ImageJ-friendly TIFF output")

            logger.info("Computing feature range for normalization...")
            chunk_size = 10
            feat_min = float('inf')
            feat_max = float('-inf')
            for chunk_start in range(0, num_frames, chunk_size):
                chunk_end = min(chunk_start + chunk_size, num_frames)
                chunk_data = features[chunk_start:chunk_end]
                feat_min = min(feat_min, float(chunk_data.min()))
                feat_max = max(feat_max, float(chunk_data.max()))
                del chunk_data

            logger.info(f"Feature range: [{feat_min:.4f}, {feat_max:.4f}]")

            logger.info("Creating temporary uint16 memmap file...")
            uint16_temp_path = output_path / "extracted_features_uint16_temp.dat"
            features_uint16 = np.memmap(
                uint16_temp_path,
                dtype=np.uint16,
                mode='w+',
                shape=(num_frames, *feature_shape)
            )

            logger.info("Converting features to uint16 in chunks...")
            for chunk_start in tqdm(range(0, num_frames, chunk_size), desc="Converting to uint16"):
                chunk_end = min(chunk_start + chunk_size, num_frames)
                chunk_data = features[chunk_start:chunk_end]
                normalized = (chunk_data - feat_min) / (feat_max - feat_min + 1e-10)
                features_uint16[chunk_start:chunk_end] = (normalized * 65535).astype(np.uint16)
                del chunk_data, normalized

            features_uint16.flush()

            logger.info(f"Saving TIFF with ImageJ metadata (shape: {features_uint16.shape})...")
            from tifffile import imwrite
            imwrite(
                tif_path,
                features_uint16,
                imagej=True,
                metadata={'axes': 'TCYX'},
            )

            logger.info(f"Saved features as TIFF to {tif_path} ({tif_path.stat().st_size / 1024**3:.2f} GB)")

            del features_uint16
            if 'uint16_temp_path' in locals():
                try:
                    uint16_temp_path.unlink()
                except FileNotFoundError:
                    pass

            if isinstance(features, np.memmap):
                del features
                features_memmap_path.unlink()
                logger.info("Cleaned up temporary memmap file")
                features = np.load(npz_path)['features']
    
    return features


def extract_features_batch(
    model: TimeArrowNet,
    input_paths: list[str | Path],
    output_dir: str | Path,
    **kwargs: object,
) -> None:
    """Run :func:`extract_tarrow_features` on each path into a subdirectory of ``output_dir``.

    Each ``input_path`` gets ``output_dir / <stem>/`` containing that movie's NPZ
    and TIFF, mirroring single-movie layout.

    Parameters
    ----------
    input_paths
        TIFF files or directories of frames.
    output_dir
        Root folder for per-movie subfolders.
    **kwargs
        Forwarded to :func:`extract_tarrow_features` (e.g. ``device``, ``resize_shape``).
    """
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for i, input_path in enumerate(input_paths):
        logger.info(f"Processing {i+1}/{len(input_paths)}: {input_path}")
        
        # Create output subdirectory
        input_name = Path(input_path).stem
        output_subdir = output_dir / input_name
        output_subdir.mkdir(exist_ok=True)
        
        # Extract features
        extract_tarrow_features(
            model=model,
            input_path=input_path,
            output_path=output_subdir,
            **kwargs
        )
