import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from floor_segmentation.components.model_trainer import ModelTrainer, resolve_device, resolve_run_name
from floor_segmentation.entity.config_entity import ModelTrainerConfig
from floor_segmentation.utils.hf_syncer import HuggingFaceSyncer


class TrainingTest(unittest.TestCase):
    def test_auto_uses_legacy_local_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "train" / "weights" / "last.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.touch()
            config = ModelTrainerConfig(
                root_dir=root, weight_name="model.pt", data_yaml=root / "data.yaml",
                name="new_run", device="auto", train_options={}, final_validation=False,
                resume="auto",
            )
            self.assertEqual(resolve_run_name(config), "train")

    def test_auto_resumes_newest_numbered_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("experiment", "experiment2", "experiment10", "other"):
                weights = root / name / "weights"
                weights.mkdir(parents=True)
                (weights / "last.pt").touch()
            config = ModelTrainerConfig(
                root_dir=root, weight_name="model.pt", data_yaml=root / "data.yaml",
                name="experiment", device="auto", train_options={}, final_validation=False,
                resume="auto",
            )
            self.assertEqual(resolve_run_name(config), "experiment10")

    @patch("floor_segmentation.utils.hf_syncer.hf_hub_download")
    def test_restore_checks_legacy_huggingface_run(self, download):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "download.pt"
            source.write_bytes(b"checkpoint")
            download.side_effect = [Exception("404 not found"), str(source)]
            syncer = HuggingFaceSyncer.__new__(HuggingFaceSyncer)
            syncer.connected = True
            syncer.run_name = "new_run"
            syncer.save_dir = root
            syncer.hf_repo = "test/repo"
            syncer.hf_token = "test"
            syncer._hf_log = MagicMock()
            restored = syncer.restore_checkpoint()
            self.assertEqual(restored, root / "train" / "weights" / "last.pt")
            self.assertEqual(restored.read_bytes(), b"checkpoint")
            self.assertEqual(syncer.run_name, "train")

    @patch("floor_segmentation.components.model_trainer.torch.cuda")
    def test_auto_device_respects_batch(self, cuda):
        cuda.is_available.return_value = True
        cuda.device_count.return_value = 3
        self.assertEqual(resolve_device("auto", 2), [0, 1])
        cuda.is_available.return_value = False
        self.assertEqual(resolve_device("auto", 2), "cpu")
        self.assertEqual(resolve_device([1], 2), [1])

    @patch("floor_segmentation.components.model_trainer.YOLO")
    def test_training_and_best_validation(self, yolo):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            save_dir = root / "experiment"
            (save_dir / "weights").mkdir(parents=True)
            (save_dir / "weights" / "best.pt").touch()
            train_model = MagicMock()
            train_model.trainer.save_dir = save_dir
            best_model = MagicMock()
            yolo.side_effect = [train_model, best_model]
            config = ModelTrainerConfig(
                root_dir=root, weight_name="model.pt", data_yaml=root / "data.yaml",
                name="experiment", device=[0, 1],
                train_options={"batch": 2, "imgsz": 1024, "plots": True, "degrees": 5},
                final_validation=True, resume=False,
            )
            ModelTrainer(config).train(run_name="experiment")
            self.assertEqual(train_model.train.call_args.kwargs["degrees"], 5)
            self.assertEqual(train_model.train.call_args.kwargs["device"], [0, 1])
            self.assertEqual(train_model.train.call_args.kwargs["save_dir"], str(save_dir.resolve()))
            self.assertEqual(best_model.val.call_args.kwargs["device"], 0)
            self.assertEqual(Path(yolo.call_args.args[0]), save_dir / "weights" / "best.pt")

    def test_resume_replaces_legacy_output_path(self):
        from ultralytics.cfg import get_cfg, get_save_dir
        from ultralytics.engine.trainer import BaseTrainer

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "last.pt"
            checkpoint.touch()
            expected = root / "actual_run"
            old_args = vars(get_cfg()).copy()
            old_args.update(project=r"runs\object_dataset_yolo26", data="missing.yaml",
                            save_dir="old/output")
            trainer = BaseTrainer.__new__(BaseTrainer)
            trainer.args = SimpleNamespace(resume=str(checkpoint), data="current.yaml")
            with patch("ultralytics.engine.trainer.load_checkpoint",
                       return_value=(SimpleNamespace(args=old_args), None)):
                trainer.check_resume({"save_dir": str(expected)})
            self.assertEqual(get_save_dir(trainer.args), expected.resolve())


if __name__ == "__main__":
    unittest.main()
