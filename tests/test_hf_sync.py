import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from floor_segmentation.utils.hf_syncer import HuggingFaceSyncer


class SyncTest(unittest.TestCase):
    def make_syncer(self, root):
        syncer = HuggingFaceSyncer.__new__(HuggingFaceSyncer)
        syncer.save_dir = root
        syncer.run_name = "run"
        syncer.connected = True
        syncer.hf_repo = "test/repo"
        syncer.hf_token = "test"
        syncer.api = MagicMock()
        syncer._hf_log = MagicMock()
        return syncer

    def test_uploads_snapshot_and_verifies_remote_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            last = root / "run" / "weights" / "last.pt"
            last.parent.mkdir(parents=True)
            last.write_bytes(b"checkpoint")
            old = time.time() - 10
            os.utime(last, (old, old))
            syncer = self.make_syncer(root)

            def upload(**kwargs):
                snapshot = Path(kwargs["folder_path"]) / "weights" / "last.pt"
                self.assertEqual(snapshot.read_bytes(), b"checkpoint")
                self.assertEqual(kwargs["path_in_repo"], "run")
                return SimpleNamespace(oid="commit")

            syncer.api.upload_folder.side_effect = upload
            syncer.api.get_paths_info.return_value = [SimpleNamespace(size=10)]
            self.assertTrue(syncer._sync_files())
            syncer.api.get_paths_info.assert_called_once_with(
                repo_id="test/repo", paths=["run/weights/last.pt"],
                repo_type="model", revision="commit", token="test",
            )
            syncer.api.get_paths_info.return_value = []
            self.assertFalse(syncer._sync_files())

    def test_skips_missing_or_recent_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            syncer = self.make_syncer(root)
            self.assertFalse(syncer._sync_files())
            last = root / "run" / "weights" / "last.pt"
            last.parent.mkdir(parents=True)
            last.write_bytes(b"writing")
            self.assertFalse(syncer._sync_files())
            syncer.api.upload_folder.assert_not_called()


if __name__ == "__main__":
    unittest.main()
