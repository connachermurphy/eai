"""Validate the committed OpenAI Signals review artifacts."""

from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

EXPECTED_MEASURES = {
    "us_all_messages_iwa_share",
    "us_work_related_messages_iwa_share",
}
EXPECTED_MEAN_COLUMNS = {
    "mean_us_all_messages_iwa_share",
    "mean_us_work_related_messages_iwa_share",
}
EXPECTED_USAGE_VARIANTS = {
    "mean_soc_2018_apportioned_share_of_messages",
    "mean_share_per_million_workers",
}
EXPECTED_OCCUPATIONS = 867
EXPECTED_MONTHS = 21
MAX_ALLOCATION_RESIDUAL = 1e-12

IWA_DIR = Path("output/openai_iwa_oews")
WAGE_DIR = Path("output/openai_iwa_wages")


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read one required CSV and return its header and rows."""
    if not path.is_file():
        raise ValueError(f"missing artifact: {path}")

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"missing CSV header: {path}")
        return reader.fieldnames, list(reader)


def require_columns(path: Path, header: list[str], columns: set[str]) -> None:
    """Require a set of columns in a CSV header."""
    missing = columns.difference(header)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")


def require_measure_counts(
    path: Path,
    rows: list[dict[str, str]],
    expected_per_measure: int,
) -> None:
    """Require both measures with the expected number of rows each."""
    counts = Counter(row["openai_measure"] for row in rows)
    if set(counts) != EXPECTED_MEASURES:
        raise ValueError(
            f"{path}: expected measures {sorted(EXPECTED_MEASURES)}, "
            f"found {sorted(counts)}"
        )
    unexpected = {
        measure: count
        for measure, count in counts.items()
        if count != expected_per_measure
    }
    if unexpected:
        raise ValueError(
            f"{path}: expected {expected_per_measure} rows per measure, "
            f"found {unexpected}"
        )


def check_mean_summary() -> None:
    """Check the committed two-measure SOC 2018 mean summary."""
    path = IWA_DIR / "openai_soc2018_mean_summary.csv"
    header, rows = read_rows(path)
    require_columns(path, header, {"soc_2018", *EXPECTED_MEAN_COLUMNS})

    soc_codes = [row["soc_2018"] for row in rows]
    if len(rows) != EXPECTED_OCCUPATIONS or len(set(soc_codes)) != len(rows):
        raise ValueError(
            f"{path}: expected {EXPECTED_OCCUPATIONS} unique occupations, "
            f"found {len(rows)} rows and {len(set(soc_codes))} unique codes"
        )


def check_iwa_audits() -> None:
    """Check measure/month coverage and allocation recovery."""
    checks_path = IWA_DIR / "openai_iwa_oews_month_checks.csv"
    header, rows = read_rows(checks_path)
    require_columns(
        checks_path,
        header,
        {"openai_measure", "month", "allocation_residual"},
    )
    require_measure_counts(checks_path, rows, EXPECTED_MONTHS)

    month_counts = Counter((row["openai_measure"], row["month"]) for row in rows)
    if any(count != 1 for count in month_counts.values()):
        raise ValueError(f"{checks_path}: duplicate measure/month rows")

    max_residual = max(abs(float(row["allocation_residual"])) for row in rows)
    if max_residual > MAX_ALLOCATION_RESIDUAL:
        raise ValueError(
            f"{checks_path}: max allocation residual {max_residual} exceeds "
            f"{MAX_ALLOCATION_RESIDUAL}"
        )

    unmatched_path = IWA_DIR / "openai_iwa_unmatched.csv"
    unmatched_header, unmatched = read_rows(unmatched_path)
    require_columns(
        unmatched_path,
        unmatched_header,
        {"openai_measure", "month", "iwa_id"},
    )
    require_measure_counts(unmatched_path, unmatched, EXPECTED_MONTHS)
    unmatched_labels = {row["iwa_id"] for row in unmatched}
    if unmatched_labels != {"Other IWA"}:
        raise ValueError(
            f"{unmatched_path}: expected only 'Other IWA', "
            f"found {sorted(unmatched_labels)}"
        )

    report_path = IWA_DIR / "iwa_openai_oews_report.md"
    if not report_path.is_file():
        raise ValueError(f"missing artifact: {report_path}")
    report = report_path.read_text(encoding="utf-8")
    for measure in EXPECTED_MEASURES:
        if f"| {measure} |" not in report:
            raise ValueError(f"{report_path}: missing measure {measure!r}")


def check_wage_outputs() -> None:
    """Check the committed two-measure wage-analysis artifacts."""
    panel_path = WAGE_DIR / "openai_usage_wage_analysis_panel.csv"
    panel_header, panel = read_rows(panel_path)
    require_columns(panel_path, panel_header, {"openai_measure", "soc_2018"})
    require_measure_counts(panel_path, panel, EXPECTED_OCCUPATIONS)

    for filename, variant_column in (
        ("openai_usage_wage_correlations.csv", "usage_variant"),
        ("winsor_bounds.csv", "usage_column"),
    ):
        path = WAGE_DIR / filename
        header, rows = read_rows(path)
        require_columns(path, header, {"openai_measure", variant_column})
        require_measure_counts(path, rows, len(EXPECTED_USAGE_VARIANTS))
        variants = {row[variant_column] for row in rows}
        if variants != EXPECTED_USAGE_VARIANTS:
            raise ValueError(
                f"{path}: expected usage variants "
                f"{sorted(EXPECTED_USAGE_VARIANTS)}, found {sorted(variants)}"
            )

    report_path = WAGE_DIR / "openai_usage_wage_report.md"
    if not report_path.is_file():
        raise ValueError(f"missing artifact: {report_path}")
    report = report_path.read_text(encoding="utf-8")
    for label in ("All U.S. messages", "Work-related U.S. messages"):
        if label not in report:
            raise ValueError(f"{report_path}: missing measure label {label!r}")

    for figure in (
        "mean_share_vs_wages.png",
        "mean_share_per_million_workers_vs_wages.png",
    ):
        path = WAGE_DIR / "figures" / figure
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"missing or empty artifact: {path}")


def main() -> int:
    """Run all committed-output checks."""
    try:
        check_mean_summary()
        check_iwa_audits()
        check_wage_outputs()
    except (KeyError, ValueError) as error:
        print(f"OpenAI output check failed: {error}", file=sys.stderr)
        return 1

    print("OpenAI committed outputs are complete for both IWA measures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
