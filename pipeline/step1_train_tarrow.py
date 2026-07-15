"""
TArrow model training wrapper.

This module provides a wrapper around the TArrow training script with:
- Proper random seed control for reproducibility
- Simplified configuration interface
- Integration with the budding detection pipeline
"""

import sys
import logging
from pathlib import Path

import torch
import tifffile
from torch.utils.data import ConcatDataset

# Add external tarrow to path
TARROW_PATH = Path(__file__).parent.parent / "external" / "tarrow"
sys.path.insert(0, str(TARROW_PATH))

# Import tarrow modules after path is set
import tarrow  # noqa: E402,F401 # type: ignore
from tarrow.models import TimeArrowNet  # noqa: E402 # type: ignore
from tarrow.data import TarrowDataset, get_augmenter  # noqa: E402 # type: ignore
from tarrow.utils import seed as set_tarrow_seed  # noqa: E402 # type: ignore

from .config import TArrowConfig, set_random_seeds  # noqa: E402

logger = logging.getLogger(__name__)


def _build_dataset(
    imgs: str | Path,
    split: tuple[float, float],
    size: tuple[int, ...],
    config: TArrowConfig,
    n_frames: int,
    delta_frames: list[int],
    augmenter: object | None = None,
    permute: bool = True,
    random_crop: bool = True,
    reject_background: bool = False,
) -> TarrowDataset:
    """Build a TArrow dataset with given parameters."""
    
    # Load image from file path and handle multi-channel data
    # Our TIFF files have structure: (T, C, H, W) where T=frames, C=channels, H=height, W=width
    # For example: (217, 4, 512, 512) = 217 time frames x 4 channels x 512x512 pixels
    imgs_array = tifffile.imread(str(imgs))
    
    # If 4D (T, C, H, W), select the first channel to get 3D
    if imgs_array.ndim == 4:
        logger.info(f"Multi-channel input detected: {imgs_array.shape}")
        # Select first channel -> (T, H, W)
        imgs_array = imgs_array[:, 0, ...]
        logger.info(f"Selected first channel: {imgs_array.shape}")
    
    # Pass as 3D array with channels=0 to avoid double-adding channel dimension
    return TarrowDataset(
        imgs=imgs_array,
        split_start=split[0],
        split_end=split[1],
        n_images=None,
        n_frames=n_frames,
        delta_frames=delta_frames,
        subsample=config.subsample,
        size=size,
        mode="flip",
        permute=permute,
        augmenter=augmenter,
        device="cpu",
        channels=0,  # Use 0 since we already selected channel, will add the channel dim
        binarize=False,
        random_crop=random_crop,
        reject_background=reject_background,
    )


def _create_loader(dataset: ConcatDataset, config: TArrowConfig, num_samples: int, sequential: bool = False) -> torch.utils.data.DataLoader:
    """Create a data loader with reproducible sampling."""
    
    # Set generator for reproducibility
    generator = torch.Generator()
    generator.manual_seed(config.seed)
    
    if sequential:
        indices = torch.multinomial(
            torch.ones(len(dataset)),
            num_samples,
            replacement=True,
            generator=generator
        ).tolist()
        subset = torch.utils.data.Subset(dataset, indices)
        sampler = torch.utils.data.SequentialSampler(subset)
    else:
        sampler = torch.utils.data.RandomSampler(
            dataset,
            replacement=True,
            num_samples=num_samples,
            generator=generator
        )
    
    return torch.utils.data.DataLoader(
        dataset,
        sampler=sampler,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        drop_last=False,
        persistent_workers=True if config.num_workers > 0 else False,
        worker_init_fn=lambda worker_id: set_random_seeds(config.seed + worker_id)
    )


def _get_paths_recursive(paths: list[str], level: int = 0) -> list[str]:
    """Recursively get paths to images or directories."""
    input_rec = paths
    for i in range(level):
        new_inps = []
        for path_str in input_rec:
            path = Path(path_str)
            if path.is_dir():
                children = [
                    x for x in path.iterdir() 
                    if x.is_dir() or x.suffix in ['.tif', '.tiff']
                ]
                new_inps.extend(children)
            elif path.suffix in ['.tif', '.tiff']:
                new_inps.append(path)
        input_rec = new_inps
    return input_rec


def train_tarrow_model(
    config: TArrowConfig,
    input_train: list[str],
    output_dir: str,
) -> TimeArrowNet:
    """
    Train a TArrow model for temporal feature learning.
    
    Args:
        config: TArrow configuration object (hyperparameters only)
        input_train: List of training data paths (required)
        output_dir: Output directory for model and checkpoints (required)
        
    Returns:
        Trained TimeArrowNet model
    """
    
    # Set all random seeds for reproducibility
    set_random_seeds(config.seed)
    set_tarrow_seed(config.seed)
    
    # Set device
    if config.gpu:
        device, n_gpus = tarrow.utils.set_device(config.gpu)
        if n_gpus > 1:
            raise NotImplementedError("Multi-GPU training not implemented.")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    logger.info(f"Using device: {device}")
    
    # Build output directory path
    output_path = Path(output_dir)
    logger.info(f"Output directory: {output_path}")
    
    # Note: TimeArrowNet will create the directory in its outdir setter
    # Do NOT create it here - it expects the directory to not exist
    
    # Get augmenter
    augmenter = get_augmenter(config.augment)
    
    # Get input paths (both train and val use same data, but split differently)
    inputs_train = _get_paths_recursive(input_train, level=0)
    inputs_val = _get_paths_recursive(input_train, level=0)  # Same data, different train/val split
    
    logger.info(f"Input files: {len(inputs_train)}")
    logger.info(f"Training split ranges: {config.split_train}")
    logger.info(f"Validation split ranges: {config.split_val}")
    
    # Build datasets
    logger.info("Building training datasets...")
    data_train = ConcatDataset([
        _build_dataset(
            inp,  # Pass the path string directly, not wrapped in a list
            split=split,
            size=(config.patch_size,) * 2,
            config=config,
            n_frames=config.n_frames,
            delta_frames=config.delta,
            augmenter=augmenter,
            reject_background=config.reject_background,
        )
        for split in config.split_train
        for inp in inputs_train
    ])
    
    logger.info("Building validation datasets...")
    data_val = ConcatDataset([
        _build_dataset(
            inp,  # Pass the path string directly, not wrapped in a list
            split=split,
            size=(config.patch_size,) * 2,
            config=config,
            n_frames=config.n_frames,
            delta_frames=config.delta,
        )
        for split in config.split_val
        for inp in inputs_val
    ])
    
    # Create data loaders
    loader_train = _create_loader(
        data_train,
        config=config,
        num_samples=config.train_samples_per_epoch,
    )
    
    loader_val = _create_loader(
        data_val,
        config=config,
        num_samples=config.val_samples_per_epoch,
    )
    
    logger.info(f"Training set: {len(data_train)} images")
    logger.info(f"Validation set: {len(data_val)} images")

    # Create model
    model = TimeArrowNet(
        backbone=config.backbone,
        projection_head="minimal_batchnorm",
        classification_head="minimal",
        n_frames=config.n_frames,
        n_input_channels=config.channels if config.channels > 0 else 1,
        n_features=config.features,
        device=device,
        symmetric=config.perm_equiv,
        outdir=output_path,
    )
    model.to(device)
    
    logger.info(
        f"Model parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M"
    )
    
    # Train model
    logger.info("Starting training...")
    model.fit(
        loader_train=loader_train,
        loader_val=loader_val,
        lr=config.learning_rate,
        lr_scheduler="cyclic",
        lr_patience=50,
        epochs=config.epochs,
        steps_per_epoch=config.train_samples_per_epoch // config.batch_size,
        visual_datasets=tuple(),  # Disable visualizations for faster training
        visual_dataset_frequency=0,
        tensorboard=True,
        save_checkpoint_every=config.save_checkpoint_every,
        lambda_decorrelation=config.decor_loss,
    )
    
    logger.info(f"Training complete. Model saved to {output_path}")
    
    return model


def load_trained_model(
    model_dir: str | Path,
    device: str = "cpu",
    from_state_dict: bool = True
) -> TimeArrowNet:
    """
    Load a trained TArrow model from disk.
    
    Args:
        model_dir: Directory containing the saved model
        device: Device to load the model on
        from_state_dict: Whether to load from state dict (True) or full model (False)
        
    Returns:
        Loaded TimeArrowNet model
    """
    model_dir = Path(model_dir)
    
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")
    
    logger.info(f"Loading model from {model_dir}")
    
    model = TimeArrowNet.from_folder(
        model_folder=model_dir,
        from_state_dict=from_state_dict,
        map_location=device,
        ignore_commit=True,
    )
    
    model.eval()
    
    return model
