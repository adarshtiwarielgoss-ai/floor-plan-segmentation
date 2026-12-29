from floor_segmentation.constants import *
import os
from floor_segmentation.utils.dataset_paths import dataset_paths, find_dataset_dir
from pathlib import Path
from floor_segmentation.utils.common import (
                                              read_yaml,
                                              create_directories
                                            )

from floor_segmentation.entity.config_entity import (DataIngestionConfig,
                                                DataValidationConfig,
                                                ModelTrainerConfig,
                                                ModelEvaluationConfig,
                                                ModelPusherConfig,
                                                PredictionConfig
                                                )



class ConfigurationManager:
    def __init__(
        self,
        config_filepath=CONFIG_FILE_PATH,
        params_filepath=PARAMS_FILE_PATH,
    ):

        

        self.config = read_yaml(config_filepath)
        self.params = read_yaml(params_filepath)

        create_directories([self.config.artifacts_root])


    
    def get_data_ingestion_config(self) -> DataIngestionConfig:
        config = self.config.data_ingestion
        local_data_file, unzip_dir = dataset_paths(config.root_dir, config.source_URL)

        create_directories([config.root_dir])

        data_ingestion_config = DataIngestionConfig(
            root_dir=config.root_dir,
            source_URL=config.source_URL,
            local_data_file=local_data_file,
            unzip_dir=unzip_dir
        )

        return data_ingestion_config



    def get_data_validation_config(self) -> DataValidationConfig:

        config = self.config.data_validation
        ingestion = self.config.data_ingestion
        _, extraction_dir = dataset_paths(ingestion.root_dir, ingestion.source_URL)

        create_directories([config.root_dir])

        data_validation_config = DataValidationConfig(
        root_dir=Path(config.root_dir),
        unzip_data_dir=find_dataset_dir(extraction_dir),
        STATUS_FILE=Path(config.STATUS_FILE),
        )

        return data_validation_config

    


    def get_model_trainer_config(self) -> ModelTrainerConfig:
        params = self.params
        ingestion = self.config.data_ingestion
        _, extraction_dir = dataset_paths(ingestion.root_dir, ingestion.source_URL)

        # These settings control the pipeline itself. All remaining parameters
        # are forwarded to Ultralytics as training arguments.
        pipeline_keys = {
            "MODEL_NAME", "PROJECT", "NAME", "DEVICE", "RESUME",
            "FINAL_VALIDATION", "HF_SYNC_INTERVAL",
        }
        options = {
            key.lower(): value for key, value in params.items()
            if key not in pipeline_keys
        }
        options["batch"] = options.pop("batch_size")
        root_dir = Path(params.PROJECT)
        create_directories([root_dir])
        return ModelTrainerConfig(
            root_dir=root_dir,
            weight_name=params.MODEL_NAME,
            data_yaml=find_dataset_dir(extraction_dir) / "data.yaml",
            name=params.NAME,
            device=params.DEVICE,
            train_options=options,
            final_validation=params.FINAL_VALIDATION,
            resume=params.RESUME,
        )

    def get_model_evaluation_config(self) -> ModelEvaluationConfig:

        config = self.config.model_evaluation

        create_directories([config.root_dir])

        model_evaluation_config = ModelEvaluationConfig(

        root_dir=Path(config.root_dir),

        model_path=Path(config.model_path),

        data_yaml=Path(config.data_yaml),

        metric_file_name=Path(
            config.root_dir
        ) / config.metric_file_name
        )

        return model_evaluation_config




    def get_model_pusher_config(self) -> ModelPusherConfig:

        config = self.config.model_pusher

        create_directories([
        config.root_dir,
        config.saved_models_dir
        ])

        return ModelPusherConfig(

        root_dir=Path(config.root_dir),

        trained_model_dir=Path(config.trained_model_dir),

        evaluation_dir=Path(config.evaluation_dir),

        saved_models_dir=Path(config.saved_models_dir)

    )



    def get_prediction_config(self) -> PredictionConfig:

        config = self.config.prediction

        return PredictionConfig(

        model_path=Path(config.model_path),

        imgsz=config.imgsz,

        conf=config.conf,

        device=config.device,

        save=config.save

        )
