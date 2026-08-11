"""Download the final EconEvals occupation-level exposure scores.

Source: EconEvals/EconEvalsIntermediate on Hugging Face.
"""

import logging
import tempfile
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

URL = (
    "https://huggingface.co/datasets/EconEvals/EconEvalsIntermediate/resolve/"
    "main/exposure_lib/data/"
    "export-full_plus_missing_30_2_span5_5mini_v6_merged/occ_scores.xlsx"
)
OUT_DIR = Path("input")
FILENAME = "econevals_occ_scores.xlsx"


def download() -> None:
    """Download the final merged occupation score workbook atomically."""
    destination = OUT_DIR / FILENAME
    if destination.exists():
        logger.info("%s already exists, skipping", FILENAME)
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
        temporary_path.replace(destination)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    logger.info("Saved to %s", destination)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    download()
