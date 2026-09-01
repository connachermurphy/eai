"""Validate the committed work-related OpenAI Signals review artifacts."""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

EXPECTED_MEASURE = "us_work_related_messages_iwa_share"
EXPECTED_MEASURES = {EXPECTED_MEASURE}
EXPECTED_MEAN_COLUMN = "mean_us_work_related_messages_iwa_share"
EXPECTED_PC_COLUMN = f"{EXPECTED_MEAN_COLUMN}_pc"
EXPECTED_ANALYSIS_PC_COLUMN = "mean_soc_2018_apportioned_share_of_messages_pc"
FORBIDDEN_MEAN_COLUMN = "mean_us_all_messages_iwa_share"
EXPECTED_USAGE_VARIANTS = {
    "mean_soc_2018_apportioned_share_of_messages",
    "mean_share_per_million_workers",
}
EXPECTED_OCCUPATIONS = 867
EXPECTED_EXPOSURE_OCCUPATIONS = 796
EXPECTED_WAGE_ANALYSIS_SAMPLE = 780
EXPECTED_MONTHS = 21
EXPECTED_FIRST_MONTH = "2024-07-01"
EXPECTED_LAST_MONTH = "2026-03-01"
EXPECTED_OEWS_YEAR = 2024
EXPECTED_COVERAGE_COUNTS = {
    "no_onet_iwa_links": 69,
    "no_released_iwa_links": 2,
    "released_iwa_coverage": 796,
}
MAX_SOURCE_TOTAL_RESIDUAL = 0.001
MAX_ALLOCATION_RESIDUAL = 1e-12

IWA_DIR = Path("output/openai_iwa_oews")
WAGE_DIR = Path("output/openai_iwa_wages")
MANIFEST_PATH = Path("config/openai_iwa_sources.json")


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read one required CSV and return its header and rows."""
    if not path.is_file():
        raise ValueError(f"missing artifact: {path}")

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"missing CSV header: {path}")
        return reader.fieldnames, list(reader)


def read_json(path: Path) -> dict[str, object]:
    """Read one required JSON object."""
    if not path.is_file():
        raise ValueError(f"missing artifact: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


def require_columns(path: Path, header: list[str], columns: set[str]) -> None:
    """Require a set of columns in a CSV header."""
    missing = columns.difference(header)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")


def parse_float(path: Path, row: dict[str, str], column: str) -> float:
    """Parse one required finite numeric cell."""
    try:
        value = float(row[column])
    except (KeyError, ValueError) as error:
        raise ValueError(f"{path}: invalid {column}={row.get(column)!r}") from error
    if not math.isfinite(value):
        raise ValueError(f"{path}: non-finite {column}={row[column]!r}")
    return value


def parse_bool(path: Path, row: dict[str, str], column: str) -> bool:
    """Parse one strict CSV boolean cell."""
    value = row[column]
    if value not in {"True", "False"}:
        raise ValueError(f"{path}: invalid {column}={value!r}")
    return value == "True"


def require_close(
    path: Path,
    label: str,
    actual: float,
    expected: float,
    *,
    abs_tol: float = 1e-12,
) -> None:
    """Require two finite floats to agree within a strict tolerance."""
    if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=abs_tol):
        raise ValueError(f"{path}: {label} differs: {actual} != {expected}")


def expected_months() -> list[str]:
    """Return the pinned contiguous month-start window."""
    year, month = 2024, 7
    values = []
    while (year, month) <= (2026, 3):
        values.append(f"{year:04d}-{month:02d}-01")
        month += 1
        if month == 13:
            year += 1
            month = 1
    return values


def require_measure_counts(
    path: Path,
    rows: list[dict[str, str]],
    expected_per_measure: int,
) -> None:
    """Require only the work-related measure with the expected row count."""
    counts = Counter(row["openai_measure"] for row in rows)
    if set(counts) != EXPECTED_MEASURES:
        raise ValueError(
            f"{path}: expected measures {sorted(EXPECTED_MEASURES)}, "
            f"found {sorted(counts)}"
        )
    if counts[EXPECTED_MEASURE] != expected_per_measure:
        raise ValueError(
            f"{path}: expected {expected_per_measure} rows for {EXPECTED_MEASURE}, "
            f"found {counts[EXPECTED_MEASURE]}"
        )


def check_provenance() -> None:
    """Require output provenance to match the pinned input manifest exactly."""
    manifest = read_json(MANIFEST_PATH)
    provenance_path = IWA_DIR / "provenance.json"
    provenance = read_json(provenance_path)
    expected = {
        "schema_version": 1,
        "generator": "pipeline/build_openai_iwa_oews.py",
        "active_openai_measure": EXPECTED_MEASURE,
        "openai_signals": manifest["openai_signals"],
        "onet_iwa_mapping": manifest["onet_iwa_mapping"],
        "soc_2018_universe": manifest["soc_2018_universe"],
        "oews": {
            "year": EXPECTED_OEWS_YEAR,
            **manifest["oews"][str(EXPECTED_OEWS_YEAR)],
        },
    }
    if provenance != expected:
        raise ValueError(
            f"{provenance_path}: does not exactly match {MANIFEST_PATH} and "
            "the active build configuration"
        )

    openai = manifest["openai_signals"]
    if (
        openai["coverage_start"] != EXPECTED_FIRST_MONTH
        or openai["coverage_end"] != EXPECTED_LAST_MONTH
        or openai["expected_months"] != EXPECTED_MONTHS
    ):
        raise ValueError(f"{MANIFEST_PATH}: pinned coverage window changed")
    expected_source = "usa_share_of_work_related_messages_by_onet_iwa_month.csv"
    if set(openai["files"]) != {"README.pdf", expected_source}:
        raise ValueError(f"{MANIFEST_PATH}: unexpected OpenAI source-file set")


def check_mean_summary() -> dict[str, dict[str, str]]:
    """Check work-only mean shares, provenance fields, and coverage semantics."""
    path = IWA_DIR / "openai_soc2018_mean_summary.csv"
    header, rows = read_rows(path)
    required = {
        "soc_2018",
        EXPECTED_MEAN_COLUMN,
        EXPECTED_PC_COLUMN,
        "oews_tot_emp_imputed",
        "oews_a_mean",
        "oews_year",
        "onet_iwa_count",
        "released_iwa_count",
        "has_onet_iwa_mapping",
        "has_released_iwa_coverage",
        "missing_exposure_reason",
    }
    require_columns(path, header, required)
    if FORBIDDEN_MEAN_COLUMN in header:
        raise ValueError(f"{path}: stale all-message column is still present")

    soc_codes = [row["soc_2018"] for row in rows]
    if len(rows) != EXPECTED_OCCUPATIONS or len(set(soc_codes)) != len(rows):
        raise ValueError(
            f"{path}: expected {EXPECTED_OCCUPATIONS} unique occupations, "
            f"found {len(rows)} rows and {len(set(soc_codes))} unique codes"
        )

    coverage_counts: Counter[str] = Counter()
    for row in rows:
        employment = parse_float(path, row, "oews_tot_emp_imputed")
        year = parse_float(path, row, "oews_year")
        if employment < 0:
            raise ValueError(f"{path}: negative employment for {row['soc_2018']}")
        if year != EXPECTED_OEWS_YEAR:
            raise ValueError(f"{path}: unexpected OEWS year {year}")

        onet_count = int(row["onet_iwa_count"])
        released_count = int(row["released_iwa_count"])
        has_onet = parse_bool(path, row, "has_onet_iwa_mapping")
        has_released = parse_bool(path, row, "has_released_iwa_coverage")
        if has_onet != (onet_count > 0) or has_released != (released_count > 0):
            raise ValueError(
                f"{path}: inconsistent coverage flags for {row['soc_2018']}"
            )
        if released_count > onet_count:
            raise ValueError(f"{path}: released IWA count exceeds O*NET count")

        reason = row["missing_exposure_reason"]
        if not has_onet:
            expected_reason = "no_onet_iwa_links"
        elif not has_released:
            expected_reason = "no_released_iwa_links"
        else:
            expected_reason = ""
        if reason != expected_reason:
            raise ValueError(
                f"{path}: inconsistent missing_exposure_reason for {row['soc_2018']}"
            )
        category = reason or "released_iwa_coverage"
        coverage_counts[category] += 1
        share_cell = row[EXPECTED_MEAN_COLUMN]
        pc_cell = row[EXPECTED_PC_COLUMN]
        if has_released and share_cell == "":
            raise ValueError(
                f"{path}: covered occupation has missing exposure for {row['soc_2018']}"
            )
        if not has_released and share_cell != "":
            raise ValueError(
                f"{path}: unsupported occupation has numeric exposure for "
                f"{row['soc_2018']}"
            )
        if has_released:
            share = parse_float(path, row, EXPECTED_MEAN_COLUMN)
            if not 0 <= share <= 1:
                raise ValueError(f"{path}: share outside [0, 1] for {row['soc_2018']}")
        expected_pc_missing = share_cell == "" or employment == 0
        if (pc_cell == "") != expected_pc_missing:
            raise ValueError(
                f"{path}: per-worker missingness differs for {row['soc_2018']}"
            )
        if not expected_pc_missing:
            per_worker = parse_float(path, row, EXPECTED_PC_COLUMN)
            require_close(
                path,
                f"per-worker usage for {row['soc_2018']}",
                per_worker,
                float(share_cell) / employment,
                abs_tol=1e-15,
            )

    if dict(coverage_counts) != EXPECTED_COVERAGE_COUNTS:
        raise ValueError(
            f"{path}: expected coverage counts {EXPECTED_COVERAGE_COUNTS}, "
            f"found {dict(coverage_counts)}"
        )
    numeric_exposure_count = sum(row[EXPECTED_MEAN_COLUMN] != "" for row in rows)
    if numeric_exposure_count != EXPECTED_EXPOSURE_OCCUPATIONS:
        raise ValueError(
            f"{path}: expected {EXPECTED_EXPOSURE_OCCUPATIONS} numeric exposures, "
            f"found {numeric_exposure_count}"
        )
    numeric_pc_count = sum(row[EXPECTED_PC_COLUMN] != "" for row in rows)
    if numeric_pc_count != EXPECTED_EXPOSURE_OCCUPATIONS:
        raise ValueError(
            f"{path}: expected {EXPECTED_EXPOSURE_OCCUPATIONS} numeric "
            f"per-worker exposures, found {numeric_pc_count}"
        )
    return {row["soc_2018"]: row for row in rows}


def check_iwa_audits() -> None:
    """Check exact month coverage, source totals, and allocation recovery."""
    pinned_months = expected_months()
    if (
        len(pinned_months) != EXPECTED_MONTHS
        or pinned_months[0] != EXPECTED_FIRST_MONTH
        or pinned_months[-1] != EXPECTED_LAST_MONTH
    ):
        raise AssertionError("internal expected-month configuration is inconsistent")

    checks_path = IWA_DIR / "openai_iwa_oews_month_checks.csv"
    header, rows = read_rows(checks_path)
    require_columns(
        checks_path,
        header,
        {
            "openai_measure",
            "month",
            "source_iwa_share_sum",
            "allocation_residual",
        },
    )
    require_measure_counts(checks_path, rows, EXPECTED_MONTHS)
    if sorted(row["month"] for row in rows) != pinned_months:
        raise ValueError(f"{checks_path}: month set differs from pinned window")

    for row in rows:
        source_sum = parse_float(checks_path, row, "source_iwa_share_sum")
        residual = parse_float(checks_path, row, "allocation_residual")
        if abs(source_sum - 1) > MAX_SOURCE_TOTAL_RESIDUAL:
            raise ValueError(f"{checks_path}: source monthly sum outside tolerance")
        if abs(residual) > MAX_ALLOCATION_RESIDUAL:
            raise ValueError(f"{checks_path}: allocation residual exceeds tolerance")

    unmatched_path = IWA_DIR / "openai_iwa_unmatched.csv"
    unmatched_header, unmatched = read_rows(unmatched_path)
    require_columns(
        unmatched_path,
        unmatched_header,
        {"openai_measure", "month", "iwa_id", "openai_signals_version"},
    )
    require_measure_counts(unmatched_path, unmatched, EXPECTED_MONTHS)
    if sorted(row["month"] for row in unmatched) != pinned_months:
        raise ValueError(f"{unmatched_path}: month set differs from pinned window")
    if {row["iwa_id"] for row in unmatched} != {"Other IWA"}:
        raise ValueError(f"{unmatched_path}: expected only the Other IWA bucket")
    if {row["openai_signals_version"] for row in unmatched} != {"1.1"}:
        raise ValueError(f"{unmatched_path}: unexpected Signals version")

    report_path = IWA_DIR / "iwa_openai_oews_report.md"
    report = report_path.read_text(encoding="utf-8")
    for required in (
        EXPECTED_MEASURE,
        "no_onet_iwa_links",
        "no_released_iwa_links",
        "OpenAI Signals v1.1",
        f"OEWS May {EXPECTED_OEWS_YEAR}",
        EXPECTED_PC_COLUMN,
    ):
        if required not in report:
            raise ValueError(f"{report_path}: missing {required!r}")
    if "us_all_messages_iwa_share" in report:
        raise ValueError(f"{report_path}: stale all-message measure remains")


def compare_optional_float(
    path: Path,
    label: str,
    actual: str,
    expected: str,
) -> None:
    """Compare two optional numeric CSV cells."""
    if actual == "" or expected == "":
        if actual != expected:
            raise ValueError(f"{path}: {label} missingness differs")
        return
    require_close(path, label, float(actual), float(expected))


def check_wage_outputs(mean_by_soc: dict[str, dict[str, str]]) -> None:
    """Check that work-only wage artifacts are complete and current."""
    panel_path = WAGE_DIR / "openai_usage_wage_analysis_panel.csv"
    panel_header, panel = read_rows(panel_path)
    required = {
        "openai_measure",
        "soc_2018",
        "mean_soc_2018_apportioned_share_of_messages",
        EXPECTED_ANALYSIS_PC_COLUMN,
        "mean_share_per_million_workers",
        "oews_tot_emp_imputed",
        "oews_a_mean",
        "oews_year",
        "onet_iwa_count",
        "released_iwa_count",
        "has_onet_iwa_mapping",
        "has_released_iwa_coverage",
        "missing_exposure_reason",
    }
    require_columns(panel_path, panel_header, required)
    require_measure_counts(panel_path, panel, EXPECTED_OCCUPATIONS)
    keys = {(row["openai_measure"], row["soc_2018"]) for row in panel}
    if len(keys) != len(panel):
        raise ValueError(f"{panel_path}: duplicate measure/SOC rows")

    copied_columns = (
        ("oews_tot_emp_imputed", "oews_tot_emp_imputed"),
        ("oews_a_mean", "oews_a_mean"),
        ("oews_year", "oews_year"),
        ("onet_iwa_count", "onet_iwa_count"),
        ("released_iwa_count", "released_iwa_count"),
        ("has_onet_iwa_mapping", "has_onet_iwa_mapping"),
        ("has_released_iwa_coverage", "has_released_iwa_coverage"),
        ("missing_exposure_reason", "missing_exposure_reason"),
    )
    for row in panel:
        soc = row["soc_2018"]
        source = mean_by_soc.get(soc)
        if source is None:
            raise ValueError(f"{panel_path}: SOC {soc} is absent from mean summary")
        usage_cell = row["mean_soc_2018_apportioned_share_of_messages"]
        pc_cell = row[EXPECTED_ANALYSIS_PC_COLUMN]
        rate_cell = row["mean_share_per_million_workers"]
        source_usage_cell = source[EXPECTED_MEAN_COLUMN]
        source_pc_cell = source[EXPECTED_PC_COLUMN]
        if (usage_cell == "") != (source_usage_cell == ""):
            raise ValueError(f"{panel_path}: exposure missingness differs for {soc}")
        if (pc_cell == "") != (source_pc_cell == ""):
            raise ValueError(f"{panel_path}: per-worker missingness differs for {soc}")
        if (rate_cell == "") != (pc_cell == ""):
            raise ValueError(f"{panel_path}: per-million missingness differs for {soc}")
        if usage_cell != "":
            usage = parse_float(
                panel_path, row, "mean_soc_2018_apportioned_share_of_messages"
            )
            source_usage = float(source_usage_cell)
            require_close(panel_path, f"usage for {soc}", usage, source_usage)
        if pc_cell != "":
            per_worker = parse_float(panel_path, row, EXPECTED_ANALYSIS_PC_COLUMN)
            source_per_worker = float(source_pc_cell)
            require_close(
                panel_path,
                f"per-worker usage for {soc}",
                per_worker,
                source_per_worker,
                abs_tol=1e-15,
            )
            rate = parse_float(panel_path, row, "mean_share_per_million_workers")
            require_close(
                panel_path,
                f"per-million usage for {soc}",
                rate,
                per_worker * 1_000_000,
            )
        for wage_column in ("oews_tot_emp_imputed", "oews_a_mean", "oews_year"):
            compare_optional_float(
                panel_path,
                f"{wage_column} for {soc}",
                row[wage_column],
                source[wage_column],
            )
        for panel_column, source_column in copied_columns[3:]:
            if row[panel_column] != source[source_column]:
                raise ValueError(f"{panel_path}: {panel_column} differs for SOC {soc}")

    for filename, variant_column in (
        ("openai_usage_wage_correlations.csv", "usage_variant"),
        ("winsor_bounds.csv", "usage_column"),
    ):
        path = WAGE_DIR / filename
        header, rows = read_rows(path)
        require_columns(path, header, {"openai_measure", variant_column})
        require_measure_counts(path, rows, len(EXPECTED_USAGE_VARIANTS))
        per_measure = {
            measure: {
                row[variant_column] for row in rows if row["openai_measure"] == measure
            }
            for measure in EXPECTED_MEASURES
        }
        if any(
            variants != EXPECTED_USAGE_VARIANTS for variants in per_measure.values()
        ):
            raise ValueError(f"{path}: incomplete usage variants by measure")
        keys = {(row["openai_measure"], row[variant_column]) for row in rows}
        if len(keys) != len(rows):
            raise ValueError(f"{path}: duplicate measure/variant rows")
        if filename == "openai_usage_wage_correlations.csv":
            for row in rows:
                if int(row["n"]) != EXPECTED_WAGE_ANALYSIS_SAMPLE:
                    raise ValueError(
                        f"{path}: expected analysis n={EXPECTED_WAGE_ANALYSIS_SAMPLE}, "
                        f"found {row['n']}"
                    )

    report_path = WAGE_DIR / "openai_usage_wage_report.md"
    report = report_path.read_text(encoding="utf-8")
    for required in ("Work-related U.S. messages", f"{EXPECTED_OEWS_YEAR} OEWS"):
        if required not in report:
            raise ValueError(f"{report_path}: missing {required!r}")
    if "All U.S. messages" in report or "two usage columns" in report:
        raise ValueError(f"{report_path}: stale two-measure language remains")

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
        check_provenance()
        mean_by_soc = check_mean_summary()
        check_iwa_audits()
        check_wage_outputs(mean_by_soc)
    except (csv.Error, json.JSONDecodeError, KeyError, OSError, ValueError) as error:
        print(f"OpenAI output check failed: {error}", file=sys.stderr)
        return 1

    print("OpenAI committed outputs are complete for the work-related IWA measure")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
