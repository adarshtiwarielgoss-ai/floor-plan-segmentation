"""Resolve dataset paths consistently from the configured source URL."""

from hashlib import sha256
from pathlib import Path


def dataset_paths(root_dir: Path, source_url: str) -> tuple[Path, Path]:
    """Return the ZIP cache path and extraction directory for this source."""
    if not source_url.strip():
        raise ValueError("data_ingestion.source_URL must not be empty")
    key = sha256(source_url.strip().encode("utf-8")).hexdigest()[:16]
    root = Path(root_dir)
    named_archives = sorted(root.glob(f"{key}__*.zip"))
    if len(named_archives) > 1:
        raise ValueError(f"Multiple cached ZIP files for source {key}: {named_archives}")
    archive = named_archives[0] if named_archives else root / f"{key}.zip"
    return archive, root / "extracted" / key


def find_dataset_dir(extraction_dir: Path) -> Path:
    """Locate the dataset root inside an extracted archive."""
    matches = sorted(Path(extraction_dir).rglob("data.yaml"))
    if not matches:
        raise FileNotFoundError(f"No data.yaml found under {extraction_dir}. Run data ingestion first.")
    if len(matches) > 1:
        raise ValueError(f"Multiple data.yaml files found under {extraction_dir}: {matches}")
    return matches[0].parent
