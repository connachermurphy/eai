"""Analyze OpenAI IWA occupation usage against OEWS wages."""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

from eai.codebook import update_codebook
from eai.plot import apply_theme
from eai.utils import get_logger

log = get_logger(__name__)
apply_theme()

DEFAULT_PANEL = Path("output") / "openai_iwa_oews" / "openai_soc2018_mean_summary.csv"
DEFAULT_OUT = Path("output") / "openai_iwa_wages"
USAGE_COL = "mean_soc_2018_apportioned_share_of_messages"
PER_WORKER_COL = f"{USAGE_COL}_pc"
WAGE_COL = "oews_a_mean"
EMP_COL = "oews_tot_emp_imputed"
PER_MILLION_WORKERS_COL = "mean_share_per_million_workers"
DEFAULT_WINSOR_LOWER = 0.01
DEFAULT_WINSOR_UPPER = 0.99
POINT_COLOR = "#4C72B0"
POINT_SIZE_MIN = 14
POINT_SIZE_MAX = 80
POINT_SIZE_LOWER = 0.05
POINT_SIZE_UPPER = 0.95

MEASURE_LABELS = {
    "us_work_related_messages_iwa_share": "Work-related U.S. messages",
}

MEASURE_COLUMNS = {
    "us_work_related_messages_iwa_share": "mean_us_work_related_messages_iwa_share",
}
MEASURE_PER_WORKER_COLUMNS = {
    measure: f"{column}_pc" for measure, column in MEASURE_COLUMNS.items()
}

USAGE_VARIANTS = {
    USAGE_COL: {
        "label": "Mean apportioned share",
        "axis_label": "Mean apportioned share of messages",
        "formatter": "percent",
    },
    PER_MILLION_WORKERS_COL: {
        "label": "Mean apportioned share per million workers",
        "axis_label": "Mean apportioned share per million workers",
        "formatter": "per_million",
    },
}


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(
        description="Analyze OpenAI IWA occupation usage against OEWS wages."
    )
    parser.add_argument(
        "--panel",
        type=Path,
        default=DEFAULT_PANEL,
        help=f"Mean OpenAI IWA/OEWS occupation panel (default: {DEFAULT_PANEL}).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output directory (default: {DEFAULT_OUT}).",
    )
    parser.add_argument(
        "--winsor-lower",
        type=float,
        default=DEFAULT_WINSOR_LOWER,
        help=f"Lower winsorization quantile (default: {DEFAULT_WINSOR_LOWER}).",
    )
    parser.add_argument(
        "--winsor-upper",
        type=float,
        default=DEFAULT_WINSOR_UPPER,
        help=f"Upper winsorization quantile (default: {DEFAULT_WINSOR_UPPER}).",
    )
    return parser.parse_args()


def reshape_wide_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Reshape the wide mean summary to long form for analysis."""
    expected_usage_columns = [
        *MEASURE_COLUMNS.values(),
        *MEASURE_PER_WORKER_COLUMNS.values(),
    ]
    missing = [col for col in expected_usage_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Input panel is missing expected usage columns: {missing}")

    id_cols = [
        "soc_2018",
        "title_2018",
        "group_id",
        "oews_tot_emp_imputed",
        "oews_tot_emp_adjusted",
        "oews_emp_was_imputed",
        "oews_a_mean",
        "oews_a_median",
        "oews_broad_match",
        "oews_soc_2018_broad",
        "oews_year",
        "onet_iwa_count",
        "released_iwa_count",
        "has_onet_iwa_mapping",
        "has_released_iwa_coverage",
        "missing_exposure_reason",
    ]
    rows = []
    for measure, column in MEASURE_COLUMNS.items():
        sub = df[id_cols].copy()
        sub["openai_measure"] = measure
        sub[USAGE_COL] = df[column]
        sub[PER_WORKER_COL] = df[MEASURE_PER_WORKER_COLUMNS[measure]]
        rows.append(sub)
    panel = pd.concat(rows, ignore_index=True)
    usage_missing = panel[USAGE_COL].isna()
    expected_missing = ~panel["has_released_iwa_coverage"]
    reason_missing = panel["missing_exposure_reason"].fillna("").ne("")
    invalid = usage_missing.ne(expected_missing) | reason_missing.ne(expected_missing)
    if invalid.any():
        raise ValueError(
            "Exposure missingness, released-IWA coverage, and missingness reason "
            "must agree; invalid rows: "
            f"{panel.loc[invalid, 'soc_2018'].head(10).tolist()}"
        )

    employment = panel[EMP_COL]
    if employment.lt(0).any():
        raise ValueError("Input panel contains negative imputed employment")
    expected_pc_missing = usage_missing | employment.isna() | employment.eq(0)
    pc_missing = panel[PER_WORKER_COL].isna()
    if pc_missing.ne(expected_pc_missing).any():
        raise ValueError(
            "Per-worker usage must be missing exactly when exposure is missing "
            "or imputed employment is zero or missing"
        )
    comparable = ~expected_pc_missing
    expected_pc = panel.loc[comparable, USAGE_COL] / employment.loc[comparable]
    if not np.allclose(
        panel.loc[comparable, PER_WORKER_COL],
        expected_pc,
        rtol=1e-12,
        atol=1e-15,
    ):
        raise ValueError(
            "Per-worker usage differs from apportioned share divided by "
            "imputed employment"
        )
    return panel[
        [
            "openai_measure",
            "soc_2018",
            "title_2018",
            "group_id",
            USAGE_COL,
            PER_WORKER_COL,
            "oews_tot_emp_imputed",
            "oews_tot_emp_adjusted",
            "oews_emp_was_imputed",
            "oews_a_mean",
            "oews_a_median",
            "oews_broad_match",
            "oews_soc_2018_broad",
            "oews_year",
            "onet_iwa_count",
            "released_iwa_count",
            "has_onet_iwa_mapping",
            "has_released_iwa_coverage",
            "missing_exposure_reason",
        ]
    ]


def validate_oews_year(df: pd.DataFrame) -> int:
    """Require one explicit, integral OEWS year in the input panel."""
    if "oews_year" not in df.columns:
        raise ValueError("Input panel is missing required column: oews_year")
    years = pd.to_numeric(df["oews_year"], errors="coerce")
    if years.isna().any() or not np.isfinite(years).all():
        raise ValueError("Input panel contains missing or invalid oews_year values")
    unique = years.unique()
    if len(unique) != 1 or unique[0] != int(unique[0]):
        raise ValueError(f"Expected one integral OEWS year, found {unique.tolist()}")
    return int(unique[0])


def validate_winsor_bounds(lower: float, upper: float) -> None:
    """Validate winsorization quantile bounds."""
    if not 0 <= lower < upper <= 1:
        raise ValueError(
            "Expected winsorization bounds to satisfy "
            f"0 <= lower < upper <= 1, got lower={lower}, upper={upper}"
        )


def winsor_col(column: str) -> str:
    """Return the winsorized column name."""
    return f"{column}_winsorized"


def add_usage_columns(
    df: pd.DataFrame,
    winsor_lower: float,
    winsor_upper: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add employment-normalized usage and winsorized analysis columns."""
    df = df.copy()
    df[PER_MILLION_WORKERS_COL] = df[PER_WORKER_COL] * 1_000_000

    rows = []
    for measure, sub in df.groupby("openai_measure"):
        for column in USAGE_VARIANTS:
            lower = sub[column].quantile(winsor_lower)
            upper = sub[column].quantile(winsor_upper)
            mask = df["openai_measure"] == measure
            df.loc[mask, winsor_col(column)] = df.loc[mask, column].clip(
                lower=lower,
                upper=upper,
            )
            rows.append(
                {
                    "openai_measure": measure,
                    "usage_column": column,
                    "winsorized_column": winsor_col(column),
                    "winsor_lower_quantile": winsor_lower,
                    "winsor_upper_quantile": winsor_upper,
                    "winsor_lower_value": lower,
                    "winsor_upper_value": upper,
                }
            )
    return df, pd.DataFrame(rows)


def weighted_corr(x: pd.Series, y: pd.Series, weights: pd.Series) -> float:
    """Compute an employment-weighted Pearson correlation."""
    data = pd.concat([x, y, weights], axis=1).dropna()
    if len(data) < 2:
        return np.nan

    x_values = data.iloc[:, 0].astype(float)
    y_values = data.iloc[:, 1].astype(float)
    w_values = data.iloc[:, 2].astype(float)
    positive = w_values > 0
    x_values = x_values[positive]
    y_values = y_values[positive]
    w_values = w_values[positive]
    if len(x_values) < 2 or w_values.sum() <= 0:
        return np.nan

    x_mean = np.average(x_values, weights=w_values)
    y_mean = np.average(y_values, weights=w_values)
    x_centered = x_values - x_mean
    y_centered = y_values - y_mean
    cov = np.average(x_centered * y_centered, weights=w_values)
    x_var = np.average(x_centered**2, weights=w_values)
    y_var = np.average(y_centered**2, weights=w_values)
    if x_var <= 0 or y_var <= 0:
        return np.nan
    return cov / np.sqrt(x_var * y_var)


def weighted_rank_corr(x: pd.Series, y: pd.Series, weights: pd.Series) -> float:
    """Compute an employment-weighted Spearman rank correlation."""
    return weighted_corr(x.rank(), y.rank(), weights)


def build_correlations(
    df: pd.DataFrame,
    winsor_bounds: pd.DataFrame,
) -> pd.DataFrame:
    """Compute wage/usage correlations by OpenAI measure and usage variant."""
    rows = []
    for measure, measure_df in df.groupby("openai_measure"):
        for usage_col, meta in USAGE_VARIANTS.items():
            col = winsor_col(usage_col)
            data = measure_df[[WAGE_COL, EMP_COL, usage_col, col]].dropna()
            data = data[data[EMP_COL] > 0]
            bounds = winsor_bounds[
                (winsor_bounds["openai_measure"] == measure)
                & (winsor_bounds["usage_column"] == usage_col)
            ].iloc[0]
            rows.append(
                {
                    "openai_measure": measure,
                    "measure_label": MEASURE_LABELS.get(measure, measure),
                    "usage_variant": usage_col,
                    "usage_label": meta["label"],
                    "usage_column": col,
                    "weight_column": EMP_COL,
                    "wage_column": WAGE_COL,
                    "n": len(data),
                    "weighted_pearson": weighted_corr(
                        data[WAGE_COL], data[col], data[EMP_COL]
                    ),
                    "weighted_spearman": weighted_rank_corr(
                        data[WAGE_COL], data[col], data[EMP_COL]
                    ),
                    "pearson": data[WAGE_COL].corr(data[col], method="pearson"),
                    "spearman": data[WAGE_COL].corr(data[col], method="spearman"),
                    "mean_usage": data[usage_col].mean(),
                    "median_usage": data[usage_col].median(),
                    "winsor_lower_quantile": bounds["winsor_lower_quantile"],
                    "winsor_upper_quantile": bounds["winsor_upper_quantile"],
                    "winsor_lower_value": bounds["winsor_lower_value"],
                    "winsor_upper_value": bounds["winsor_upper_value"],
                }
            )
    return pd.DataFrame(rows)


def format_wage(x: float, _pos: int) -> str:
    """Format wage ticks as thousands of dollars."""
    return f"${x / 1000:.0f}k"


def format_percent(x: float, _pos: int) -> str:
    """Format share ticks as percentages."""
    return f"{x * 100:.1f}%"


def format_per_million(x: float, _pos: int) -> str:
    """Format per-worker usage ticks compactly."""
    return f"{x:.3g}"


def employment_size_bounds(df: pd.DataFrame) -> tuple[float, float]:
    """Return employment bounds used for point-size scaling."""
    employment = df[EMP_COL].dropna()
    lower = employment.quantile(POINT_SIZE_LOWER)
    upper = employment.quantile(POINT_SIZE_UPPER)
    if pd.isna(lower) or pd.isna(upper) or lower == upper:
        return employment.min(), employment.max()
    return lower, upper


def employment_marker_sizes(
    employment: pd.Series,
    bounds: tuple[float, float],
) -> pd.Series:
    """Map employment to marker area, clipping extremes for legibility."""
    lower, upper = bounds
    if pd.isna(lower) or pd.isna(upper) or lower == upper:
        return pd.Series(POINT_SIZE_MIN, index=employment.index)

    clipped = employment.clip(lower=lower, upper=upper)
    scaled = (clipped - lower) / (upper - lower)
    return POINT_SIZE_MIN + (POINT_SIZE_MAX - POINT_SIZE_MIN) * scaled


def add_best_fit_line(
    ax: plt.Axes,
    x: pd.Series,
    y: pd.Series,
    weights: pd.Series,
) -> None:
    """Draw a light employment-weighted OLS line for y on x."""
    data = pd.concat([x, y, weights], axis=1).dropna()
    data = data[data.iloc[:, 2] > 0]
    if len(data) < 2:
        return

    x_values = data.iloc[:, 0].astype(float)
    y_values = data.iloc[:, 1].astype(float)
    w_values = data.iloc[:, 2].astype(float)
    if x_values.nunique() < 2:
        return

    x_mean = np.average(x_values, weights=w_values)
    y_mean = np.average(y_values, weights=w_values)
    x_centered = x_values - x_mean
    y_centered = y_values - y_mean
    x_var = np.average(x_centered**2, weights=w_values)
    if pd.isna(x_var) or x_var == 0:
        return

    slope = np.average(x_centered * y_centered, weights=w_values) / x_var
    intercept = y_mean - slope * x_mean
    x_min = x_values.min()
    x_max = x_values.max()
    ax.plot(
        [x_min, x_max],
        [intercept + slope * x_min, intercept + slope * x_max],
        color="black",
        linewidth=1.2,
        alpha=0.35,
    )


def add_panel_heading(
    ax: plt.Axes,
    label: str,
    weighted_pearson: float,
    weighted_spearman: float,
    spearman: float,
    n_obs: int,
) -> None:
    """Add a compact panel title with stats in parentheses."""
    stats = (
        f"(weighted r={weighted_pearson:.2f}, "
        f"weighted rho={weighted_spearman:.2f}, "
        f"rho={spearman:.2f}, n={n_obs:,})"
    )
    ax.set_title(
        f"{label}\n{stats}",
        fontsize=11,
        pad=7,
        fontweight="bold",
    )


def figure_note(width: int, oews_year: int) -> str:
    """Return wrapped figure notes."""
    text = (
        "Sources: OpenAI Signals IWA monthly files, O*NET 30.2, and BLS OEWS "
        f"May {oews_year} national estimates. Usage is employment-apportioned from IWA "
        "to SOC 2018, averaged across months, and winsorized p1/p99 within each "
        "OpenAI measure for plotting and correlations. Marker size is imputed "
        "employment clipped p5/p95. Gray line is employment-weighted OLS."
    )
    return textwrap.fill(text, width=width, break_on_hyphens=False)


def save_scatter(
    df: pd.DataFrame,
    correlations: pd.DataFrame,
    usage_col: str,
    out_dir: Path,
    oews_year: int,
) -> Path:
    """Save a scatter of usage against wages for each active measure."""
    measures = sorted(df["openai_measure"].unique())
    fig, axes_grid = plt.subplots(
        1,
        len(measures),
        figsize=(6.4 * len(measures), 4.8),
        sharey=True,
        squeeze=False,
    )
    axes = axes_grid[0]
    size_bounds = employment_size_bounds(df)
    plot_col = winsor_col(usage_col)
    meta = USAGE_VARIANTS[usage_col]

    for ax, (measure, sub) in zip(
        axes,
        ((measure, df[df["openai_measure"] == measure]) for measure in measures),
        strict=True,
    ):
        plot_df = sub[[plot_col, WAGE_COL, EMP_COL]].dropna()
        plot_df = plot_df[plot_df[EMP_COL] > 0]
        sizes = employment_marker_sizes(plot_df[EMP_COL], size_bounds)
        ax.scatter(
            plot_df[plot_col],
            plot_df[WAGE_COL],
            s=sizes,
            color=POINT_COLOR,
            alpha=0.55,
            linewidths=0,
        )
        add_best_fit_line(
            ax,
            plot_df[plot_col],
            plot_df[WAGE_COL],
            plot_df[EMP_COL],
        )
        corr = correlations[
            (correlations["openai_measure"] == measure)
            & (correlations["usage_variant"] == usage_col)
        ].iloc[0]
        add_panel_heading(
            ax,
            MEASURE_LABELS.get(measure, measure),
            corr["weighted_pearson"],
            corr["weighted_spearman"],
            corr["spearman"],
            int(corr["n"]),
        )
        ax.set_xlabel(meta["axis_label"])
        if meta["formatter"] == "percent":
            ax.xaxis.set_major_formatter(ticker.FuncFormatter(format_percent))
        else:
            ax.xaxis.set_major_formatter(ticker.FuncFormatter(format_per_million))
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(format_wage))

    axes[0].set_ylabel(f"{oews_year} OEWS annual mean wage")
    fig.suptitle(f"{meta['label']} and wages", fontsize=15)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.78, bottom=0.30)
    fig.text(
        0.02,
        0.035,
        figure_note(90 * len(measures), oews_year),
        ha="left",
        va="bottom",
        fontsize=8,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "mean_share" if usage_col == USAGE_COL else "mean_share_per_million_workers"
    path = out_dir / f"{stem}_vs_wages.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def write_report(
    out_dir: Path,
    panel_path: Path,
    panel: pd.DataFrame,
    correlations: pd.DataFrame,
    figure_paths: list[Path],
    oews_year: int,
) -> Path:
    """Write a compact Markdown report for the analysis outputs."""
    corr_view = correlations[
        [
            "measure_label",
            "usage_label",
            "n",
            "weighted_pearson",
            "weighted_spearman",
            "pearson",
            "spearman",
        ]
    ].copy()
    corr_view = corr_view.rename(
        columns={
            "measure_label": "measure",
            "usage_label": "usage",
        }
    )
    summary = (
        panel.groupby("openai_measure", as_index=False)
        .agg(
            occupations=("soc_2018", "nunique"),
            occupations_with_exposure=(USAGE_COL, "count"),
            occupations_with_wage=(WAGE_COL, "count"),
            analysis_sample=(
                "soc_2018",
                lambda soc: (
                    panel.loc[soc.index, [USAGE_COL, WAGE_COL]]
                    .notna()
                    .all(axis=1)
                    .sum()
                ),
            ),
        )
        .replace({"openai_measure": MEASURE_LABELS})
    )
    coverage = (
        panel.assign(
            coverage_category=lambda df: (
                df["missing_exposure_reason"]
                .fillna("")
                .replace("", "released_iwa_coverage")
            )
        )
        .groupby("coverage_category", as_index=False)
        .agg(
            occupations=("soc_2018", "nunique"),
            occupations_with_wage=(WAGE_COL, "count"),
        )
    )

    def markdown_table(df: pd.DataFrame) -> str:
        rows = [
            "| " + " | ".join(df.columns) + " |",
            "| " + " | ".join(["---"] * len(df.columns)) + " |",
        ]
        for _, row in df.iterrows():
            values = []
            for value in row:
                if isinstance(value, float):
                    values.append(f"{value:.3f}")
                else:
                    values.append(str(value))
            rows.append("| " + " | ".join(values) + " |")
        return "\n".join(rows)

    figures = "\n".join(f"- `{path}`" for path in figure_paths)
    report = f"""# OpenAI IWA Usage and OEWS Wages

Input panel: `{panel_path}`

This analysis reads the across-month mean work-related OpenAI IWA occupation usage
file and compares usage with {oews_year} OEWS annual mean wages. It reports both
employment-weighted and unweighted Pearson/Spearman correlations.

## Coverage

{markdown_table(summary)}

### IWA mapping and released-label coverage

{markdown_table(coverage)}

## Correlations

{markdown_table(corr_view)}

## Outputs

- `openai_usage_wage_analysis_panel.csv`
- `openai_usage_wage_correlations.csv`
- `winsor_bounds.csv`
{figures}

## Notes

- `Mean apportioned share` is the monthly IWA-to-SOC 2018 usage share averaged
  across all available months.
- `Mean apportioned share per million workers` multiplies the canonical
  per-worker `_pc` field by one million. The input validation also requires
  `_pc` to equal mean apportioned share divided by imputed OEWS employment.
- Correlations use p1/p99 winsorized usage values within each OpenAI measure
  and usage variant.
- Weighted correlations use `oews_tot_emp_imputed` as weights.
- The full 867-occupation universe is retained. Missing exposure with
  `missing_exposure_reason=no_onet_iwa_links` means the occupation has no O*NET IWA
  mapping; `no_released_iwa_links` means it has IWA mappings but none appears
  separately in the OpenAI release. Exposure is missing in both cases; numeric
  zero is reserved for occupations with released-IWA coverage.
"""
    path = out_dir / "openai_usage_wage_report.md"
    path.write_text(report, encoding="utf-8")
    return path


def write_output_codebook(
    out_dir: Path,
    winsor_lower: float,
    winsor_upper: float,
    oews_year: int,
) -> None:
    """Write the codebook for the outputs in this directory."""
    winsor_def = f"winsorized at the {winsor_lower:g}/{winsor_upper:g} quantiles"
    update_codebook(
        out_dir / "codebook.md",
        section="openai_iwa_wages",
        title="OpenAI usage wage analysis",
        source="analysis/openai_iwa_wages.py",
        intro=(
            "Built from openai_soc2018_mean_summary.csv (see "
            "output/openai_iwa_oews/codebook.md for the input's variables). "
            "Only the work-related U.S. message series is analyzed. Usage "
            "shares are proportions in [0, 1]. The source `_pc` column and "
            "the AEI `_pc` columns are per worker; "
            "mean_share_per_million_workers rescales the OpenAI `_pc` value "
            "by 1,000,000 for readability."
        ),
        files=[
            {
                "name": "openai_usage_wage_analysis_panel.csv",
                "description": (
                    "Long-form SOC 2018 panel, one row per occupation and "
                    "OpenAI measure."
                ),
                "columns": [
                    (
                        "openai_measure",
                        "OpenAI Signals series; this work-only analysis contains "
                        "us_work_related_messages_iwa_share.",
                    ),
                    ("soc_2018", "Six-digit SOC 2018 occupation code."),
                    ("title_2018", "SOC 2018 occupation title."),
                    (
                        "group_id",
                        "Connected-component ID of the SOC 2010<->2018 "
                        "crosswalk graph.",
                    ),
                    (
                        USAGE_COL,
                        "Mean employment-apportioned OpenAI message share for "
                        "the occupation across available months; missing when "
                        "no separately released linked IWA can contribute.",
                    ),
                    (
                        PER_WORKER_COL,
                        f"{USAGE_COL} divided by {EMP_COL}, copied from the "
                        "canonical mean summary `_pc` field. Scale is share "
                        "per worker; zero employment and missing exposure are "
                        "missing.",
                    ),
                    (
                        EMP_COL,
                        "OEWS employment after broad-code adjustment, with "
                        "missing values filled with the median (from the "
                        "input summary).",
                    ),
                    (
                        "oews_tot_emp_adjusted",
                        "OEWS employment after the broad-code adjustment, "
                        "before imputation.",
                    ),
                    (
                        "oews_emp_was_imputed",
                        "True when oews_tot_emp_adjusted is missing, so "
                        f"{EMP_COL} holds the median-employment fill value.",
                    ),
                    (WAGE_COL, f"OEWS annual mean wage (May {oews_year})."),
                    ("oews_a_median", "OEWS annual median wage."),
                    (
                        "oews_broad_match",
                        "True when OEWS matched via the broad-code fallback.",
                    ),
                    (
                        "oews_soc_2018_broad",
                        "Broad code used for the fallback; NA for exact matches.",
                    ),
                    ("oews_year", "OEWS reference year for employment and wages."),
                    (
                        "onet_iwa_count",
                        "Number of O*NET 30.2 IWAs linked to the occupation.",
                    ),
                    (
                        "released_iwa_count",
                        "Number of linked IWA labels released separately by OpenAI.",
                    ),
                    (
                        "has_onet_iwa_mapping",
                        "True when the occupation has at least one O*NET IWA link.",
                    ),
                    (
                        "has_released_iwa_coverage",
                        "True when a linked IWA appears separately in the "
                        "OpenAI release.",
                    ),
                    (
                        "missing_exposure_reason",
                        "Why exposure is missing: no_onet_iwa_links, "
                        "no_released_iwa_links, or blank when released-label "
                        "coverage exists.",
                    ),
                    (
                        PER_MILLION_WORKERS_COL,
                        f"{PER_WORKER_COL} times 1,000,000 (usage share per "
                        "million workers).",
                    ),
                    (
                        f"{USAGE_COL}_winsorized",
                        f"{USAGE_COL} {winsor_def} within each OpenAI measure.",
                    ),
                    (
                        f"{PER_MILLION_WORKERS_COL}_winsorized",
                        f"{PER_MILLION_WORKERS_COL} {winsor_def} within each "
                        "OpenAI measure.",
                    ),
                ],
            },
            {
                "name": "openai_usage_wage_correlations.csv",
                "description": (
                    "Correlations between winsorized usage and the annual "
                    "mean wage, one row per OpenAI measure and usage variant."
                ),
                "columns": [
                    ("openai_measure", "OpenAI Signals series."),
                    ("measure_label", "Display label for the measure."),
                    (
                        "usage_variant",
                        f"Usage column analyzed: {USAGE_COL} or "
                        f"{PER_MILLION_WORKERS_COL}.",
                    ),
                    ("usage_label", "Display label for the usage variant."),
                    (
                        "usage_column",
                        "Winsorized usage column the correlations use.",
                    ),
                    ("weight_column", f"Employment weight column ({EMP_COL})."),
                    ("wage_column", f"Wage column ({WAGE_COL}, levels)."),
                    ("n", "Occupations in the sample."),
                    ("weighted_pearson", "Employment-weighted Pearson correlation."),
                    (
                        "weighted_spearman",
                        "Employment-weighted Pearson correlation on ranks.",
                    ),
                    ("pearson", "Unweighted Pearson correlation."),
                    ("spearman", "Unweighted Spearman correlation."),
                    ("mean_usage", "Unweighted mean of the raw usage column."),
                    ("median_usage", "Unweighted median of the raw usage column."),
                    ("winsor_lower_quantile", "Lower quantile used for winsorization."),
                    ("winsor_upper_quantile", "Upper quantile used for winsorization."),
                    (
                        "winsor_lower_value",
                        "Data value at the lower winsorization quantile.",
                    ),
                    (
                        "winsor_upper_value",
                        "Data value at the upper winsorization quantile.",
                    ),
                ],
            },
            {
                "name": "winsor_bounds.csv",
                "description": (
                    "Winsorization bounds applied to each usage column, per "
                    "OpenAI measure."
                ),
                "columns": [
                    ("openai_measure", "OpenAI Signals series."),
                    ("usage_column", "Raw usage column winsorized."),
                    ("winsorized_column", "Name of the winsorized column."),
                    ("winsor_lower_quantile", "Lower quantile used for winsorization."),
                    ("winsor_upper_quantile", "Upper quantile used for winsorization."),
                    (
                        "winsor_lower_value",
                        "Data value at the lower winsorization quantile.",
                    ),
                    (
                        "winsor_upper_value",
                        "Data value at the upper winsorization quantile.",
                    ),
                ],
            },
        ],
    )
    log.info("Updated codebook: %s", out_dir / "codebook.md")


def main() -> None:
    """Run the analysis."""
    args = parse_args()
    validate_winsor_bounds(args.winsor_lower, args.winsor_upper)
    if not args.panel.exists():
        raise FileNotFoundError(f"Missing input panel: {args.panel}")

    wide_panel = pd.read_csv(args.panel)
    oews_year = validate_oews_year(wide_panel)
    panel = reshape_wide_panel(wide_panel)
    log.info(
        "Loaded %s: %d occupations, %d analysis rows",
        args.panel,
        len(wide_panel),
        len(panel),
    )

    panel, winsor_bounds = add_usage_columns(
        panel,
        winsor_lower=args.winsor_lower,
        winsor_upper=args.winsor_upper,
    )
    correlations = build_correlations(panel, winsor_bounds)

    args.out.mkdir(parents=True, exist_ok=True)
    panel_path = args.out / "openai_usage_wage_analysis_panel.csv"
    corr_path = args.out / "openai_usage_wage_correlations.csv"
    bounds_path = args.out / "winsor_bounds.csv"
    panel.to_csv(panel_path, index=False)
    correlations.to_csv(corr_path, index=False)
    winsor_bounds.to_csv(bounds_path, index=False)
    log.info("Saved analysis panel: %s", panel_path)
    log.info("Saved correlations: %s", corr_path)
    log.info("Saved winsor bounds: %s", bounds_path)

    write_output_codebook(
        args.out,
        args.winsor_lower,
        args.winsor_upper,
        oews_year,
    )

    figure_dir = args.out / "figures"
    figure_paths = [
        save_scatter(panel, correlations, USAGE_COL, figure_dir, oews_year),
        save_scatter(
            panel,
            correlations,
            PER_MILLION_WORKERS_COL,
            figure_dir,
            oews_year,
        ),
    ]
    for path in figure_paths:
        log.info("Saved figure: %s", path)

    report_path = write_report(
        args.out,
        args.panel,
        panel,
        correlations,
        figure_paths,
        oews_year,
    )
    log.info("Saved report: %s", report_path)


if __name__ == "__main__":
    main()
