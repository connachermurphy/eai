"""Regression tests for the OpenAI Signals source and exposure contracts."""

from __future__ import annotations

import csv
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.openai_iwa_wages import (
    PER_MILLION_WORKERS_COL,
    PER_WORKER_COL,
    USAGE_COL,
    add_usage_columns,
    reshape_wide_panel,
)
from pipeline.build_openai_iwa_oews import (
    OPENAI_IWA_FILES,
    build_mean_summary,
    load_openai_iwa_files,
    validate_pinned_file,
)


def month_starts() -> list[str]:
    """Return the pinned 21-month source window."""
    return (
        pd.date_range("2024-07-01", "2026-03-01", freq="MS")
        .strftime("%Y-%m-%d")
        .tolist()
    )


def valid_source_rows() -> list[dict[str, str]]:
    """Return a minimal valid source contract with two labels per month."""
    return [
        {"month": month, "iwa_cleaned": label, "share_of_messages": share}
        for month in month_starts()
        for label, share in (("4.A.1.a.1", "0.50000"), ("Other IWA", "0.50000"))
    ]


def source_manifest() -> dict[str, object]:
    """Return the manifest fields consumed by the source-table validator."""
    return {
        "openai_signals": {
            "coverage_start": "2024-07-01",
            "coverage_end": "2026-03-01",
            "expected_months": 21,
            "expected_iwa_labels": 2,
            "release_version": "test",
        }
    }


class OpenAISourceContractTests(unittest.TestCase):
    """Exercise source parsing and pinned-file validation failure modes."""

    def write_source(self, directory: Path, rows: list[dict[str, str]]) -> Path:
        """Write rows to the source filename expected by the loader."""
        path = directory / OPENAI_IWA_FILES[0]["file_name"]
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["month", "iwa_cleaned", "share_of_messages"],
            )
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_valid_source_contract_loads(self) -> None:
        """A balanced, precise, normalized source passes validation."""
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            self.write_source(directory, valid_source_rows())
            loaded = load_openai_iwa_files(directory, source_manifest())

        self.assertEqual(len(loaded), 42)
        self.assertEqual(loaded["month"].nunique(), 21)
        self.assertEqual(set(loaded["openai_signals_version"]), {"test"})

    def test_source_contract_rejects_common_mutations(self) -> None:
        """Keys, dates, precision, range, and totals are fail-closed."""
        cases: dict[str, list[dict[str, str]]] = {}

        duplicate = valid_source_rows()
        duplicate.append(duplicate[0].copy())
        cases["duplicate"] = duplicate

        month_drift = valid_source_rows()
        for row in month_drift[-2:]:
            row["month"] = "2026-04-01"
        cases["month window"] = month_drift

        bad_precision = valid_source_rows()
        bad_precision[0]["share_of_messages"] = "0.5"
        cases["precision"] = bad_precision

        bad_range = valid_source_rows()
        bad_range[0]["share_of_messages"] = "1.10000"
        cases["range"] = bad_range

        bad_total = valid_source_rows()
        bad_total[0]["share_of_messages"] = "0.40000"
        cases["monthly total"] = bad_total

        for label, rows in cases.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                self.write_source(directory, rows)
                with self.assertRaises(ValueError):
                    load_openai_iwa_files(directory, source_manifest())

    def test_pinned_file_requires_exact_size_and_hash(self) -> None:
        """Pinned provenance detects byte-size and checksum drift."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.csv"
            content = b"signals\n"
            path.write_bytes(content)
            valid = {
                "bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
            validate_pinned_file(path, valid, "test source")

            with self.assertRaises(ValueError):
                validate_pinned_file(path, {**valid, "bytes": len(content) + 1}, "x")
            with self.assertRaises(ValueError):
                validate_pinned_file(path, {**valid, "sha256": "0" * 64}, "x")


def wage_input_rows() -> pd.DataFrame:
    """Return covered and unsupported occupations for reshape validation."""
    common = {
        "title_2018": "Test occupation",
        "group_id": 1,
        "oews_tot_emp_imputed": 100.0,
        "oews_tot_emp_adjusted": 100.0,
        "oews_emp_was_imputed": False,
        "oews_a_mean": 50_000.0,
        "oews_a_median": 45_000.0,
        "oews_broad_match": False,
        "oews_soc_2018_broad": np.nan,
        "oews_year": 2024,
    }
    return pd.DataFrame(
        [
            {
                **common,
                "soc_2018": "11-1111",
                "mean_us_work_related_messages_iwa_share": 0.0,
                "mean_us_work_related_messages_iwa_share_pc": 0.0,
                "onet_iwa_count": 1,
                "released_iwa_count": 1,
                "has_onet_iwa_mapping": True,
                "has_released_iwa_coverage": True,
                "missing_exposure_reason": "",
            },
            {
                **common,
                "soc_2018": "11-1112",
                "mean_us_work_related_messages_iwa_share": np.nan,
                "mean_us_work_related_messages_iwa_share_pc": np.nan,
                "onet_iwa_count": 0,
                "released_iwa_count": 0,
                "has_onet_iwa_mapping": False,
                "has_released_iwa_coverage": False,
                "missing_exposure_reason": "no_onet_iwa_links",
            },
        ]
    )


class ExposureMissingnessTests(unittest.TestCase):
    """Lock the distinction between supported zero and unsupported missing."""

    def test_covered_zero_and_unsupported_missing_are_preserved(self) -> None:
        """Reshaping does not conflate a genuine zero with non-estimability."""
        panel = reshape_wide_panel(wage_input_rows()).set_index("soc_2018")
        self.assertEqual(
            panel.loc["11-1111", USAGE_COL],
            0.0,
        )
        self.assertEqual(panel.loc["11-1111", PER_WORKER_COL], 0.0)
        self.assertTrue(pd.isna(panel.loc["11-1112", USAGE_COL]))
        self.assertTrue(pd.isna(panel.loc["11-1112", PER_WORKER_COL]))

    def test_reshape_rejects_coverage_missingness_disagreement(self) -> None:
        """A numeric unsupported exposure fails before wage analysis."""
        invalid = wage_input_rows()
        invalid.loc[1, "mean_us_work_related_messages_iwa_share"] = 0.0
        with self.assertRaises(ValueError):
            reshape_wide_panel(invalid)

    def test_reshape_rejects_inconsistent_per_worker_usage(self) -> None:
        """The canonical `_pc` value must equal raw share divided by employment."""
        invalid = wage_input_rows()
        invalid.loc[0, "mean_us_work_related_messages_iwa_share_pc"] = 0.1
        with self.assertRaisesRegex(ValueError, "Per-worker usage differs"):
            reshape_wide_panel(invalid)

    def test_per_million_usage_rescales_canonical_per_worker_usage(self) -> None:
        """The wage rate is derived from `_pc`, not independently recomputed."""
        panel = pd.DataFrame(
            {
                "openai_measure": ["us_work_related_messages_iwa_share"],
                USAGE_COL: [0.5],
                PER_WORKER_COL: [0.0002],
            }
        )
        result, _ = add_usage_columns(panel, 0.01, 0.99)
        self.assertEqual(result.loc[0, PER_MILLION_WORKERS_COL], 200.0)


class MeanSummaryPerCapitaTests(unittest.TestCase):
    """Exercise canonical per-worker measure construction."""

    def test_build_mean_summary_adds_pc_and_recodes_zero_employment(self) -> None:
        """Mean shares are divided by employment with zero denominators missing."""
        common = {
            "openai_measure": "us_work_related_messages_iwa_share",
            "month": "2026-01-01",
            "title_2018": "Test occupation",
            "group_id": 1,
            "oews_emp_was_imputed": False,
            "oews_a_mean": 50_000.0,
            "oews_a_median": 45_000.0,
            "oews_broad_match": False,
            "oews_soc_2018_broad": np.nan,
            "oews_year": 2024,
            "onet_iwa_count": 1,
            "released_iwa_count": 1,
            "has_onet_iwa_mapping": True,
            "has_released_iwa_coverage": True,
            "missing_exposure_reason": "",
        }
        summary = pd.DataFrame(
            [
                {
                    **common,
                    "soc_2018": "11-1111",
                    "soc_2018_apportioned_share_of_messages": 0.2,
                    "oews_tot_emp_imputed": 100.0,
                    "oews_tot_emp_adjusted": 100.0,
                },
                {
                    **common,
                    "soc_2018": "11-1112",
                    "soc_2018_apportioned_share_of_messages": 0.1,
                    "oews_tot_emp_imputed": 0.0,
                    "oews_tot_emp_adjusted": 0.0,
                },
            ]
        )

        result = build_mean_summary(summary).set_index("soc_2018")

        self.assertEqual(
            result.loc["11-1111", "mean_us_work_related_messages_iwa_share_pc"],
            0.002,
        )
        self.assertTrue(
            pd.isna(result.loc["11-1112", "mean_us_work_related_messages_iwa_share_pc"])
        )


if __name__ == "__main__":
    unittest.main()
