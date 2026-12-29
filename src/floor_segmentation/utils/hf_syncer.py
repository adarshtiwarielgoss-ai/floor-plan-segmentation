import os
import logging
import threading
import shutil
import tempfile
import time
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi, login, hf_hub_download
from huggingface_hub.utils import disable_progress_bars

from floor_segmentation import logger
from floor_segmentation.utils.run_names import matching_run_names


load_dotenv()

# Disable Hugging Face progress bars globally.
disable_progress_bars()


class HuggingFaceSyncer(threading.Thread):

    def __init__(
        self,
        save_dir="artifacts/model_trainer",
        interval=3600,
        run_name="train",
    ):
        super().__init__(daemon=True)

        self.save_dir = Path(save_dir).resolve()
        self.interval = interval
        self.run_name = run_name

        self.stop_event = threading.Event()

        self.hf_token = os.getenv("HF_TOKEN")
        self.hf_repo = os.getenv("HF_REPO_ID")

        self.api = None
        self.connected = False

        # Local log file for all Hugging Face operations.
        self.hf_log_file = self.save_dir / "hf_sync.log"

        self._setup_hf_logger()

        self._connect()

    # ============================================================
    # HF LOGGING
    # ============================================================

    def _setup_hf_logger(self):

        self.save_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.file_logger = logging.getLogger(
            "floor_segmentation.huggingface"
        )

        self.file_logger.setLevel(logging.INFO)

        self.file_logger.propagate = False

        # Prevent duplicate handlers.
        if not self.file_logger.handlers:

            file_handler = logging.FileHandler(
                self.hf_log_file,
                encoding="utf-8",
            )

            file_handler.setLevel(logging.INFO)

            formatter = logging.Formatter(
                "%(asctime)s | %(levelname)s | %(message)s"
            )

            file_handler.setFormatter(formatter)

            self.file_logger.addHandler(
                file_handler
            )

    def _hf_log(
        self,
        message,
        level="info",
    ):

        if level == "error":

            self.file_logger.error(
                message
            )

        elif level == "warning":

            self.file_logger.warning(
                message
            )

        else:

            self.file_logger.info(
                message
            )

    # ============================================================
    # CONNECT TO HUGGING FACE
    # ============================================================

    def _connect(self):

        if not self.hf_token or not self.hf_repo:

            self._hf_log(
                "HF_TOKEN or HF_REPO_ID is not configured."
            )

            return

        try:

            # Suppress Hugging Face login output.
            with open(
                os.devnull,
                "w"
            ) as devnull:

                with redirect_stdout(devnull):

                    with redirect_stderr(devnull):

                        login(
                            token=self.hf_token,
                            add_to_git_credential=False,
                        )

                        self.api = HfApi(
                            token=self.hf_token
                        )

            self.connected = True

            self._hf_log(
                f"Successfully connected to Hugging Face repository: "
                f"{self.hf_repo}"
            )

            # ONLY HF message shown in terminal.
            logger.info(
                "[HF] Hugging Face connected successfully."
            )

        except Exception as e:

            self.connected = False
            self.api = None

            self._hf_log(
                f"Connection failed: {repr(e)}",
                level="error",
            )

            logger.error(
                "[HF] Hugging Face connection failed. "
                "Check artifacts/model_trainer/hf_sync.log."
            )

    # ============================================================
    # CHECKPOINT RESTORE
    # ============================================================

    def restore_checkpoint(self):
        if not self.connected:
            self._hf_log("Restore skipped because Hugging Face is not connected.", level="warning")
            return None

        # Ultralytics may have incremented the configured run name.
        try:
            files = self.api.list_repo_files(
                repo_id=self.hf_repo, repo_type="model", token=self.hf_token
            )
            names = [
                parts[0] for path in files
                if len(parts := path.split("/")) == 3 and parts[1:] == ["weights", "last.pt"]
            ]
            candidates = matching_run_names(self.run_name, names)
        except Exception as exc:
            self._hf_log(f"Could not list runs: {exc!r}", level="warning")
            candidates = []
        # Older pipeline runs used train/weights/last.pt.
        for name in dict.fromkeys((*candidates, self.run_name, "train")):
            filename = f"{name}/weights/last.pt"
            self._hf_log(f"Checking Hugging Face for {filename}...")
            try:
                with open(os.devnull, "w") as devnull:
                    with redirect_stdout(devnull), redirect_stderr(devnull):
                        downloaded_file = hf_hub_download(
                            repo_id=self.hf_repo,
                            filename=filename,
                            repo_type="model",
                            token=self.hf_token,
                        )
            except Exception as exc:
                message = str(exc).lower()
                if "404" in message or "not found" in message:
                    continue
                self._hf_log(f"Checkpoint restore failed: {exc!r}", level="error")
                return None

            import shutil
            local_checkpoint = self.save_dir / filename
            local_checkpoint.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(downloaded_file, local_checkpoint)
            self.run_name = name
            self._hf_log(f"Checkpoint restored: {local_checkpoint}")
            return local_checkpoint

        self._hf_log("No matching checkpoint found on Hugging Face.")
        return None

    # ============================================================
    # BACKGROUND THREAD
    # ============================================================

    def run(self):

        if not self.connected:
            return

        self._hf_log(
            "Background Hugging Face synchronization started. "
            f"First sync will happen after {self.interval} seconds."
        )

        while not self.stop_event.is_set():

            # ====================================================
            # WAIT FIRST
            # ====================================================
            # No upload immediately after start.
            self.stop_event.wait(
                self.interval
            )

            # If stop() was called during the wait,
            # do not perform another background upload.
            if self.stop_event.is_set():
                break

            try:

                self._sync_files()

            except Exception as e:

                self._hf_log(
                    f"Background synchronization failed: {repr(e)}",
                    level="error",
                )

    # ============================================================
    # SYNC TRAINING FILES
    # ============================================================

    @property
    def run_dir(self):
        """The absolute output directory shared with the trainer."""
        return self.save_dir / self.run_name

    def _copy_stable_file(self, source, destination):
        """Copy a completed file without uploading a checkpoint being written."""
        try:
            before = source.stat()
            if before.st_size == 0 or time.time() - before.st_mtime < 2:
                return False
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            after = source.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                destination.unlink(missing_ok=True)
                return False
            return True
        except OSError as exc:
            self._hf_log(f"Could not snapshot {source}: {exc}", level="warning")
            destination.unlink(missing_ok=True)
            return False

    def _sync_files(self, final=False):
        if not self.connected:
            return False

        last = self.run_dir / "weights" / "last.pt"
        # A final save can be very recent. Allow the write to finish.
        attempts = 10 if final else 1
        for attempt in range(attempts):
            try:
                ready = last.is_file() and last.stat().st_size > 0 and time.time() - last.stat().st_mtime >= 2
            except OSError:
                ready = False
            if ready:
                break
            if attempt + 1 < attempts:
                time.sleep(1)
        else:
            self._hf_log(f"No stable checkpoint yet at {last}; sync skipped.", level="warning")
            return False

        try:
            # Upload a snapshot, so training may continue writing its own files.
            with tempfile.TemporaryDirectory(prefix="yolo-hf-") as temporary:
                snapshot = Path(temporary)
                if not self._copy_stable_file(last, snapshot / "weights" / "last.pt"):
                    self._hf_log(f"Checkpoint changed during copy: {last}; sync skipped.", level="warning")
                    return False

                for relative in (
                    "weights/best.pt", "results.csv", "args.yaml", "results.png",
                    "confusion_matrix.png", "confusion_matrix_normalized.png", "labels.jpg",
                ):
                    source = self.run_dir / relative
                    if source.is_file():
                        self._copy_stable_file(source, snapshot / relative)

                expected_size = (snapshot / "weights" / "last.pt").stat().st_size
                remote_path = f"{self.run_name}/weights/last.pt"
                commit = self.api.upload_folder(
                    folder_path=str(snapshot),
                    path_in_repo=self.run_name,
                    repo_id=self.hf_repo,
                    repo_type="model",
                    commit_message="Auto-sync training artifacts",
                    token=self.hf_token,
                )
                files = self.api.get_paths_info(
                    repo_id=self.hf_repo, paths=[remote_path],
                    repo_type="model", revision=commit.oid, token=self.hf_token,
                )
                if not any(getattr(item, "size", None) == expected_size for item in files):
                    self._hf_log(f"Remote verification failed for {remote_path}.", level="error")
                    return False

            message = f"Verified {last} -> {self.hf_repo}/{remote_path} ({expected_size} bytes, commit {commit.oid})"
            self._hf_log(message)
            logger.info("[HF] %s", message)
            return True
        except Exception as exc:
            self._hf_log(f"Synchronization failed for {last}: {exc!r}", level="error")
            logger.error("[HF] Synchronization failed for %s: %s", last, exc)
            return False

    # ============================================================
    # STOP THREAD AND FINAL SYNC
    # ============================================================

    def stop(self):
        self._hf_log("Stopping background synchronization...")
        self.stop_event.set()
        if self.is_alive():
            self.join()
        if self.connected:
            if self._sync_files(final=True):
                self._hf_log("Final Hugging Face synchronization verified.")
            else:
                self._hf_log("Final Hugging Face synchronization did not verify.", level="warning")
