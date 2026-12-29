from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.utils.files import increment_path

from floor_segmentation import logger
from floor_segmentation.entity.config_entity import ModelTrainerConfig
from floor_segmentation.utils.run_names import matching_run_names


def resolve_device(device, batch_size):
    """Select compatible visible GPUs for auto, or CPU without CUDA."""
    if device != "auto":
        return device
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if count == 0:
        return "cpu"
    if isinstance(batch_size, int) and batch_size > 0:
        # Distributed training requires a global batch divisible by GPU count.
        count = next(n for n in range(min(count, batch_size), 0, -1) if batch_size % n == 0)
    return 0 if count == 1 else list(range(count))


def resolve_run_name(config):
    """Choose the same output directory for training and synchronization."""
    checkpoint = find_local_checkpoint(config) if config.resume != False else None
    if checkpoint:
        return checkpoint.parent.parent.name
    if config.train_options.get("exist_ok", False):
        return config.name
    return increment_path(config.root_dir / config.name).name


def find_local_checkpoint(config):
    """Check numbered runs, then the legacy 'train' directory."""
    names = [path.name for path in config.root_dir.iterdir() if path.is_dir()] if config.root_dir.is_dir() else []
    candidates = matching_run_names(config.name, names)
    for name in dict.fromkeys((*candidates, "train")):
        path = config.root_dir / name / "weights" / "last.pt"
        if path.is_file():
            return path
    return None


class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig):
        self.config = config

    def train(self, checkpoint_path=None, run_name=None):
        config = self.config
        name = run_name or resolve_run_name(config)
        checkpoint = Path(checkpoint_path) if checkpoint_path else (
            find_local_checkpoint(config) if config.resume != False else None
        )
        resume = checkpoint is not None and checkpoint.is_file()
        if checkpoint_path and not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

        device = resolve_device(config.device, config.train_options["batch"])
        logger.info("PyTorch %s, CUDA available: %s", torch.__version__, torch.cuda.is_available())
        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                properties = torch.cuda.get_device_properties(index)
                logger.info("GPU %s: %s, %.2f GB", index, properties.name, properties.total_memory / 1024**3)
        logger.info("Training device: %s, dataset: %s", device, config.data_yaml)
        model = YOLO(str(checkpoint) if resume else config.weight_name)
        options = dict(config.train_options)
        # An absolute save_dir overrides checkpoint project paths on resume
        # and is also passed to Ultralytics' DDP subprocess.
        expected_save_dir = (config.root_dir / name).resolve()
        options.update(
            data=str(config.data_yaml),
            project=str(config.root_dir.resolve()),
            name=name,
            save_dir=str(expected_save_dir),
            device=device,
        )
        if resume:
            options["resume"] = True
        results = model.train(**options)
        save_dir = Path(model.trainer.save_dir).resolve()
        if save_dir != expected_save_dir:
            raise RuntimeError(f"Unexpected training directory {save_dir}; expected {expected_save_dir}")
        logger.info("Training completed. Results saved to %s", save_dir)

        if config.final_validation:
            best_path = save_dir / "weights" / "best.pt"
            if not best_path.is_file():
                raise FileNotFoundError(f"Best checkpoint not found: {best_path}")
            val_device = device[0] if isinstance(device, (list, tuple)) else device
            metrics = YOLO(str(best_path)).val(
                data=str(config.data_yaml),
                imgsz=options["imgsz"],
                batch=options["batch"],
                device=val_device,
                plots=options["plots"],
            )
            logger.info("Box mAP50: %s, mAP50-95: %s", metrics.box.map50, metrics.box.map)
            logger.info("Mask mAP50: %s, mAP50-95: %s", metrics.seg.map50, metrics.seg.map)
        return results
