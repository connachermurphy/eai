"""Download the final EconEvals occupation-level exposure scores.

Source: EconEvals/EconEvalsIntermediate on Hugging Face.
"""

import hashlib
import logging
import tempfile
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

REVISION = "36623d18190f3e11221c39c784e6323b6c5f3c32"
EXPECTED_SHA256 = "f005d733495315bf2bd605dba6fc7d944689311159cc608f9e91959510a3feef"
URL = (
    "https://huggingface.co/datasets/EconEvals/EconEvalsIntermediate/resolve/"
    f"{REVISION}/exposure_lib/data/"
    "export-full_plus_missing_30_2_span5_5mini_v6_merged/occ_scores.xlsx"
)
OUT_DIR = Path("input")
FILENAME = "econevals_occ_scores.xlsx"


def validate_checksum(path: Path) -> None:
    """Raise if a workbook does not match the pinned source artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    actual_sha256 = digest.hexdigest()
    if actual_sha256 != EXPECTED_SHA256:
        raise ValueError(
            f"Checksum mismatch for {path}: expected {EXPECTED_SHA256}, "
            f"got {actual_sha256}"
        )


def download() -> None:
    """Download the final merged occupation score workbook atomically."""
    destination = OUT_DIR / FILENAME
    if destination.exists():
        validate_checksum(destination)
        logger.info("%s already exists and passed checksum validation", FILENAME)
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s...", FILENAME)
    with tempfile.NamedTemporaryFile(
        dir=OUT_DIR,
        prefix=f".{FILENAME}.",
        suffix=".tmp",
        delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)

    try:
        urllib.request.urlretrieve(URL, temporary_path)
        validate_checksum(temporary_path)
        temporary_path.replace(destination)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    logger.info("Saved to %s", destination)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    download()
