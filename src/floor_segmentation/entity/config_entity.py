from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataIngestionConfig:
    root_dir: Path
    source_URL: str
    local_data_file: Path
    unzip_dir: Path



@dataclass(frozen=True)
class DataValidationConfig:

    root_dir: Path

    unzip_data_dir: Path

    STATUS_FILE: Path


@dataclass(frozen=True)
class ModelTrainerConfig:
    root_dir: Path
    weight_name: str
    data_yaml: Path
    name: str
    device: str | int | list[int]
    train_options: dict
    final_validation: bool
    resume: bool | str


@dataclass(frozen=True)
class ModelEvaluationConfig:

    root_dir: Path

    model_path: Path

    data_yaml: Path

    metric_file_name: Path




@dataclass(frozen=True)
class ModelPusherConfig:

    root_dir: Path

    trained_model_dir: Path

    evaluation_dir: Path

    saved_models_dir: Path


@dataclass(frozen=True)
class PredictionConfig:

    model_path: Path

    imgsz: int

    conf: float

    device: str

    save: bool
