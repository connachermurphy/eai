"""Regression tests for distribution source/copy selection."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pipeline import sync_distribution


class DistributionSelectionTests(unittest.TestCase):
    """Exercise complete destination-path selection and syncing."""

    def test_mappings_must_remain_within_roots(self) -> None:
        """Absolute and traversing mappings fail before any copy can occur."""
        unsafe_mappings = (
            (("../escaped.csv", "public.csv"), "source"),
            (("/tmp/escaped.csv", "public.csv"), "source"),
            (("source.csv", "../escaped.csv"), "destination"),
            (("source.csv", "/tmp/escaped.csv"), "destination"),
        )
        for mapping, label in unsafe_mappings:
            with (
                self.subTest(mapping=mapping),
                patch.object(sync_distribution, "DISTRIBUTION_MAPPINGS", (mapping,)),
                self.assertRaisesRegex(
                    ValueError,
                    rf"{label} mapping must be a relative path within",
                ),
            ):
                sync_distribution.distribution_pairs()

    def test_only_matches_complete_nested_destination(self) -> None:
        """A valid nested --only destination selects its source/copy pair."""
        mappings = (("source.csv", "nested/public.csv"),)
        with patch.object(sync_distribution, "DISTRIBUTION_MAPPINGS", mappings):
            pairs = sync_distribution.distribution_pairs(["nested/public.csv"])

        self.assertEqual(
            pairs,
            [
                (
                    Path("output/source.csv"),
                    Path("distribution/nested/public.csv"),
                )
            ],
        )

    def test_sync_creates_nested_destination_directory(self) -> None:
        """Future nested distribution mappings sync without manual setup."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output_dir = root / "output"
            distribution_dir = root / "distribution"
            output_dir.mkdir()
            (output_dir / "source.csv").write_text("value\n1\n", encoding="utf-8")

            with (
                patch.object(sync_distribution, "OUTPUT_DIR", output_dir),
                patch.object(sync_distribution, "DISTRIBUTION_DIR", distribution_dir),
                patch.object(
                    sync_distribution,
                    "DISTRIBUTION_MAPPINGS",
                    (("source.csv", "nested/public.csv"),),
                ),
            ):
                result = sync_distribution.sync_distribution(["nested/public.csv"])

            self.assertEqual(result, 0)
            self.assertEqual(
                (distribution_dir / "nested/public.csv").read_text(encoding="utf-8"),
                "value\n1\n",
            )


if __name__ == "__main__":
    unittest.main()
