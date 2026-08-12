"""Shared helpers for attaching OEWS data to SOC 2018 occupation panels."""

import logging
import math
from pathlib import Path

import pandas as pd

from eai.utils import get_logger, log_merge_diagnostics, merge_with_diagnostics


def build_soc_2018_oews_lookup(
    soc_2018: pd.DataFrame,
    oews_path: Path,
    logger: logging.Logger | None = None,
) -> pd.DataFrame:
    """Build the repository's exact-plus-broad SOC 2018 OEWS lookup."""
    log = logger or get_logger(__name__)
    if not oews_path.exists():
        raise FileNotFoundError(f"Missing OEWS file: {oews_path}")

    required_universe_columns = {"soc_2018", "title_2018"}
    missing_universe_columns = required_universe_columns - set(soc_2018.columns)
    if missing_universe_columns:
        raise ValueError(
            "SOC 2018 universe is missing required columns: "
            f"{sorted(missing_universe_columns)}"
        )
    if soc_2018["soc_2018"].duplicated().any():
        raise ValueError("SOC 2018 universe contains duplicate occupation codes")

    oews_raw = pd.read_csv(oews_path, dtype=str, keep_default_na=False)
    required_oews_columns = {
        "o_group",
        "occ_code",
        "occ_title",
        "tot_emp",
        "a_mean",
        "a_median",
    }
    missing_oews_columns = required_oews_columns - set(oews_raw.columns)
    if missing_oews_columns:
        raise ValueError(
            f"OEWS file is missing required columns: {sorted(missing_oews_columns)}"
        )

    oews = oews_raw[oews_raw["o_group"] == "detailed"][
        ["occ_code", "occ_title", "tot_emp", "a_mean", "a_median"]
    ].copy()
    oews = oews.rename(columns={"occ_code": "soc_2018"})
    suppression_tokens = {"", "*", "**", "#"}
    for column in ["tot_emp", "a_mean", "a_median"]:
        raw_values = oews[column].astype("string").str.strip()
        is_suppressed = raw_values.isna() | raw_values.isin(suppression_tokens)
        numeric_values = pd.to_numeric(
            raw_values.where(~is_suppressed),
            errors="coerce",
        ).astype(float)
        invalid_tokens = ~is_suppressed & numeric_values.isna()
        if invalid_tokens.any():
            invalid_values = oews.loc[invalid_tokens, ["soc_2018", column]]
            raise ValueError(
                f"OEWS {column} contains unrecognized nonnumeric values:\n"
                f"{invalid_values.head(10).to_string(index=False)}"
            )
        oews[column] = numeric_values
        invalid_numeric = oews[column].notna() & (
            ~oews[column].map(math.isfinite) | oews[column].lt(0)
        )
        if invalid_numeric.any():
            invalid_values = oews.loc[invalid_numeric, ["soc_2018", column]]
            raise ValueError(
                f"OEWS {column} values must be finite and nonnegative when "
                f"present:\n{invalid_values.head(10).to_string(index=False)}"
            )
    log.info("OEWS input: %d detailed occupations", len(oews))

    universe_codes = set(soc_2018["soc_2018"])
    oews_codes = set(oews["soc_2018"])

    exact = oews[oews["soc_2018"].isin(universe_codes)].copy()
    exact["broad_match"] = False
    exact["soc_2018_broad"] = pd.NA

    unmatched_codes = universe_codes - oews_codes
    unmatched_oews = oews[oews["soc_2018"].isin(oews_codes - universe_codes)]
    broad_map = pd.DataFrame(
        {"soc_2018": pd.Series(sorted(unmatched_codes), dtype="string")}
    )
    broad_map["soc_2018_broad"] = broad_map["soc_2018"].str[:6] + "0"

    broad_matched, broad_left_only, broad_right_only = merge_with_diagnostics(
        broad_map,
        unmatched_oews.rename(columns={"soc_2018": "soc_2018_broad"}),
        on="soc_2018_broad",
    )
    log_merge_diagnostics(
        broad_left_only,
        broad_right_only,
        left_label="Unmatched universe (coarsened)",
        right_label="Unmatched OEWS",
        labels=soc_2018,
        key_col="soc_2018",
        logger=log,
    )

    broad_matched = broad_matched[broad_matched["tot_emp"].notna()].copy()
    n_per_broad = broad_matched.groupby("soc_2018_broad")["soc_2018"].nunique()
    broad_matched["broad_match"] = True
    broad_matched["tot_emp_adjusted"] = broad_matched["tot_emp"] / (
        broad_matched["soc_2018_broad"].map(n_per_broad)
    )

    exact["tot_emp_adjusted"] = exact["tot_emp"]
    lookup_columns = [
        "soc_2018",
        "occ_title",
        "tot_emp",
        "a_mean",
        "a_median",
        "broad_match",
        "soc_2018_broad",
        "tot_emp_adjusted",
    ]
    lookup = pd.concat(
        [exact[lookup_columns], broad_matched[lookup_columns]],
        ignore_index=True,
    )
    if lookup["soc_2018"].duplicated().any():
        duplicates = lookup.loc[lookup["soc_2018"].duplicated(), "soc_2018"].tolist()
        raise ValueError(f"OEWS lookup contains duplicate SOC codes: {duplicates[:10]}")

    log.info(
        "OEWS lookup: %d exact + %d broad = %d total",
        len(exact),
        len(broad_matched),
        len(lookup),
    )
    return lookup


def add_oews_to_soc_2018_panel(
    panel: pd.DataFrame,
    oews_lookup: pd.DataFrame,
    exposure_column: str,
    logger: logging.Logger | None = None,
) -> pd.DataFrame:
    """Attach standardized OEWS fields and exposure-conditional imputation."""
    log = logger or get_logger(__name__)
    if exposure_column not in panel.columns:
        raise ValueError(f"Panel is missing exposure column: {exposure_column}")
    if panel["soc_2018"].duplicated().any():
        raise ValueError("SOC 2018 panel contains duplicate occupation codes")

    output = panel.merge(
        oews_lookup,
        on="soc_2018",
        how="left",
        validate="one_to_one",
    )
    output["oews_broad_match"] = output["broad_match"].fillna(False)
    output = output.rename(
        columns={
            "occ_title": "oews_occ_title",
            "tot_emp": "oews_tot_emp",
            "a_mean": "oews_a_mean",
            "a_median": "oews_a_median",
            "soc_2018_broad": "oews_soc_2018_broad",
            "tot_emp_adjusted": "oews_tot_emp_adjusted",
        }
    ).drop(columns=["broad_match"])

    output["oews_tot_emp_imputed"] = output["oews_tot_emp_adjusted"]
    has_exposure = output[exposure_column].notna()
    missing_employment_with_exposure = (
        has_exposure & output["oews_tot_emp_adjusted"].isna()
    )
    median_employment = output["oews_tot_emp_adjusted"].median()
    if missing_employment_with_exposure.any() and not math.isfinite(median_employment):
        raise ValueError(
            "Cannot impute OEWS employment because the lookup contains no "
            "finite adjusted employment values"
        )
    output.loc[
        missing_employment_with_exposure,
        "oews_tot_emp_imputed",
    ] = median_employment
    output["oews_emp_was_imputed"] = missing_employment_with_exposure

    log.info(
        "OEWS employment median=%.0f; imputed %d occupations with exposure",
        median_employment,
        missing_employment_with_exposure.sum(),
    )
    return output


OEWS_CODEBOOK_COLUMNS = [
    (
        "oews_occ_title",
        "OEWS national occupation title for the matched code.",
    ),
    (
        "oews_tot_emp",
        "Raw OEWS national total employment for the matched SOC 2018 code. "
        "For broad fallback rows, this is the raw broad-code employment before "
        "splitting; NA when missing or suppressed.",
    ),
    ("oews_a_mean", "OEWS annual mean wage."),
    ("oews_a_median", "OEWS annual median wage."),
    (
        "oews_soc_2018_broad",
        "SOC 2018 broad code used for the employment fallback; NA for exact matches.",
    ),
    (
        "oews_tot_emp_adjusted",
        "Employment after the broad-code fallback: the exact-match value, or "
        "the broad code's employment split equally across its detailed child "
        "codes without their own OEWS row.",
    ),
    (
        "oews_broad_match",
        "True when employment came from the broad-code fallback rather than an "
        "exact SOC 2018 match.",
    ),
    (
        "oews_tot_emp_imputed",
        "oews_tot_emp_adjusted with missing employment filled with the median "
        "across occupations, only when the row has an exposure estimate.",
    ),
    (
        "oews_emp_was_imputed",
        "True when the occupation has an exposure estimate but no OEWS "
        "employment, so oews_tot_emp_imputed holds the median-employment fill.",
    ),
]
