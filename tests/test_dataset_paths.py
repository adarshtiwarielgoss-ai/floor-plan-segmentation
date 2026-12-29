import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from floor_segmentation.components.data_ingestion import DataIngestion
from floor_segmentation.entity.config_entity import DataIngestionConfig
from floor_segmentation.utils.dataset_paths import dataset_paths, find_dataset_dir


class DatasetPathsTest(unittest.TestCase):
    def test_drive_share_link_download(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            url = "https://drive.google.com/file/d/example-id/view?usp=sharing"
            archive, extraction = dataset_paths(root, url)
            config = DataIngestionConfig(root, url, archive, extraction)

            def download_sample(download_url, output):
                with zipfile.ZipFile(output, "w") as zipped:
                    zipped.writestr("dataset/data.yaml", "names: [wall]")
                return output

            with patch("floor_segmentation.components.data_ingestion.gdown.download",
                       side_effect=download_sample) as download:
                DataIngestion(config).download_file()
                download.assert_called_once_with(
                    "https://drive.google.com/uc?id=example-id", str(archive)
                )
            DataIngestion(config).extract_zip_file()
            self.assertEqual(find_dataset_dir(extraction).name, "dataset")

    def test_sources_are_isolated_and_archive_uses_dataset_name(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first_url = "https://example.com/first"
            second_url = "https://example.com/second"
            for url, name in [(first_url, "first dataset"), (second_url, "second dataset")]:
                archive, extraction = dataset_paths(root, url)
                with zipfile.ZipFile(archive, "w") as zipped:
                    zipped.writestr(f"wrapper/{name}/data.yaml", "names: [wall]")
                    zipped.writestr(f"wrapper/{name}/train/images/example.txt", "sample")
                    zipped.writestr(f"wrapper/{name}/valid/images/example.txt", "sample")
                config = DataIngestionConfig(root, url, archive, extraction)
                DataIngestion(config).extract_zip_file()
                named_archive, _ = dataset_paths(root, url)
                self.assertTrue(named_archive.is_file())
                self.assertIn(name, named_archive.name)
                self.assertEqual(find_dataset_dir(extraction).name, name)
            self.assertNotEqual(dataset_paths(root, first_url)[1], dataset_paths(root, second_url)[1])

    def test_missing_and_ambiguous_dataset(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(FileNotFoundError):
                find_dataset_dir(root)
            for name in ("one", "two"):
                (root / name).mkdir()
                (root / name / "data.yaml").write_text("names: [wall]", encoding="utf-8")
            with self.assertRaises(ValueError):
                find_dataset_dir(root)


if __name__ == "__main__":
    unittest.main()
