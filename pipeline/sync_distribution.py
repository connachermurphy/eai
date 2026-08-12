"""Sync committed distribution files from generated outputs."""

from __future__ import annotations

import argparse
import filecmp
import shutil
import sys
from pathlib import Path

OUTPUT_DIR = Path("output")
DISTRIBUTION_DIR = Path("distribution")

DISTRIBUTION_MAPPINGS = (
    ("occupations_aei.csv", "occupations_aei.csv"),
    ("occupations_econevals.csv", "occupations_econevals.csv"),
    ("occupations_eloundou_et_al.csv", "occupations_eloundou_et_al.csv"),
    (
        "occupations_aei_auto_aug_2025_03_27.csv",
        "occupations_aei_auto_aug_2025_03_27.csv",
    ),
    (
        "openai_iwa_oews/openai_soc2018_mean_summary.csv",
        "occupations_openai.csv",
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy distribution CSVs from output/ into distribution/."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail if distribution files are missing or differ from output/.",
    )
    parser.add_argument(
        "--only",
        action="append",
        choices=[destination for _, destination in DISTRIBUTION_MAPPINGS],
        help=(
            "Limit syncing or checking to one relative destination path; repeat "
            "for multiple paths. By default all mappings are processed."
        ),
    )
    return parser.parse_args()


def path_within_root(root: Path, relative_path: str, label: str) -> Path:
    """Return a configured path after enforcing containment within its root."""
    relative = Path(relative_path)
    candidate = root / relative
    if relative.is_absolute() or not candidate.resolve().is_relative_to(root.resolve()):
        raise ValueError(
            f"{label} mapping must be a relative path within {root}: {relative_path}"
        )
    return candidate


def distribution_pairs(only: list[str] | None = None) -> list[tuple[Path, Path]]:
    selected = set(only) if only is not None else None
    pairs: list[tuple[Path, Path]] = []
    for source, destination in DISTRIBUTION_MAPPINGS:
        source_path = path_within_root(OUTPUT_DIR, source, "source")
        destination_path = path_within_root(
            DISTRIBUTION_DIR, destination, "destination"
        )
        if selected is None or destination in selected:
            pairs.append((source_path, destination_path))
    return pairs


def check_distribution(only: list[str] | None = None) -> int:
    errors: list[str] = []
    for source, destination in distribution_pairs(only):
        if not source.exists():
            errors.append(f"missing source: {source}")
            continue
        if not destination.exists():
            errors.append(f"missing distribution file: {destination}")
            continue
        if not filecmp.cmp(source, destination, shallow=False):
            errors.append(f"stale distribution file: {destination}")

    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1

    print("distribution files are up to date")
    return 0


def sync_distribution(only: list[str] | None = None) -> int:
    DISTRIBUTION_DIR.mkdir(parents=True, exist_ok=True)
    missing_sources = [
        source for source, _ in distribution_pairs(only) if not source.exists()
    ]
    if missing_sources:
        for source in missing_sources:
            print(f"missing source: {source}", file=sys.stderr)
        return 1

    for source, destination in distribution_pairs(only):
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        print(f"copied {source} -> {destination}")
    return 0


def main() -> int:
    args = parse_args()
    if args.check:
        return check_distribution(args.only)
    return sync_distribution(args.only)


if __name__ == "__main__":
    raise SystemExit(main())
