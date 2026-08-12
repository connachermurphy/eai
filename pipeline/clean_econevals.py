"""Build native O*NET-SOC and six-digit SOC 2018 EconEvals panels."""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from eai.codebook import update_codebook
from eai.oews import (
    OEWS_CODEBOOK_COLUMNS,
    add_oews_to_soc_2018_panel,
    build_soc_2018_oews_lookup,
)
from eai.utils import get_logger

log = get_logger(__name__)

INPUT_DIR = Path("input")
OUTPUT_DIR = Path("output")

ECONEVALS_INPUT = INPUT_DIR / "econevals_occ_scores.xlsx"
ONET_TASKS_INPUT = INPUT_DIR / "Task Statements 30.2.xlsx"
SOC_2018_UNIVERSE_INPUT = OUTPUT_DIR / "onet" / "soc_2018_to_group.csv"

NATIVE_OUTPUT = OUTPUT_DIR / "econevals_onet_soc_occupation_scores.csv"
SOC_2018_OUTPUT = OUTPUT_DIR / "occupations_econevals.csv"
DEFAULT_OEWS_YEAR = 2022
OUTPUT_TAG_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")

SOURCE_COLUMNS = [
    "Title",
    "coverage",
    "beta:interview",
    "beta:interview-fillna",
]


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the OEWS vintage and output name."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--oews-year",
        type=int,
        default=DEFAULT_OEWS_YEAR,
        help=f"OEWS year to load from output/oews (default: {DEFAULT_OEWS_YEAR}).",
    )
    parser.add_argument(
        "--output-tag",
        help=(
            "Suffix for the SOC panel CSV stem, e.g. 'oews_2024'. "
            "Defaults to no suffix for 2022 and 'oews_<year>' otherwise."
        ),
    )
    return parser.parse_args()


def get_soc_output_path(oews_year: int, output_tag: str | None) -> Path:
    """Return the SOC panel path without overwriting another OEWS vintage."""
    tag = output_tag
    if tag is not None and OUTPUT_TAG_PATTERN.fullmatch(tag) is None:
        raise ValueError(
            "--output-tag must be a filename-safe slug containing only letters, "
            "numbers, underscores, and hyphens"
        )
    if tag is None and oews_year != DEFAULT_OEWS_YEAR:
        tag = f"oews_{oews_year}"
    if tag:
        return OUTPUT_DIR / f"occupations_econevals_{tag}.csv"
    return SOC_2018_OUTPUT


def require_columns(df: pd.DataFrame, columns: list[str], label: str) -> None:
    """Raise with a useful message when an input schema is incomplete."""
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def load_econevals() -> pd.DataFrame:
    """Load and validate the published occupation-level EconEvals workbook."""
    if not ECONEVALS_INPUT.exists():
        raise FileNotFoundError(
            f"Missing {ECONEVALS_INPUT}; run pipeline/download_econevals.py first"
        )

    scores = pd.read_excel(ECONEVALS_INPUT)
    require_columns(scores, SOURCE_COLUMNS, "EconEvals occupation scores")
    unexpected = sorted(set(scores.columns) - set(SOURCE_COLUMNS))
    if unexpected:
        raise ValueError(
            f"EconEvals occupation scores contain unexpected columns: {unexpected}"
        )
    if scores[SOURCE_COLUMNS].isna().any().any():
        raise ValueError("EconEvals occupation scores contain missing source values")
    if scores["Title"].duplicated().any():
        duplicates = scores.loc[scores["Title"].duplicated(), "Title"].tolist()
        raise ValueError(f"Duplicate EconEvals occupation titles: {duplicates[:10]}")
    if not scores["coverage"].gt(0).all() or not scores["coverage"].le(1).all():
        raise ValueError(
            "EconEvals coverage values must be greater than zero and at most one"
        )
    for column in ["beta:interview", "beta:interview-fillna"]:
        if not scores[column].between(0, 1).all():
            raise ValueError(f"EconEvals {column} values must be between zero and one")

    expected_fillna = scores["beta:interview"] * scores["coverage"]
    if not np.allclose(
        scores["beta:interview-fillna"],
        expected_fillna,
        rtol=0,
        atol=1e-12,
    ):
        raise ValueError(
            "EconEvals beta:interview-fillna does not equal "
            "beta:interview multiplied by coverage"
        )

    return scores


def load_onet_occupation_tasks() -> pd.DataFrame:
    """Return one O*NET 30.2 row per data-level occupation with task counts."""
    tasks = pd.read_excel(ONET_TASKS_INPUT)
    require_columns(
        tasks,
        ["O*NET-SOC Code", "Title", "Task ID", "Task"],
        "O*NET 30.2 task statements",
    )
    if tasks[["O*NET-SOC Code", "Title", "Task ID", "Task"]].isna().any().any():
        raise ValueError("O*NET 30.2 task statements contain missing identifiers")
    for column in ["O*NET-SOC Code", "Title", "Task ID", "Task"]:
        blank_identifiers = tasks[column].astype("string").str.strip().eq("")
        if blank_identifiers.any():
            raise ValueError(
                f"O*NET 30.2 task statements contain blank {column} values"
            )
    boolean_task_ids = tasks["Task ID"].map(
        lambda value: isinstance(value, (bool, np.bool_))
    )
    if boolean_task_ids.any():
        raise ValueError("O*NET 30.2 Task IDs must not be boolean values")
    task_ids = pd.to_numeric(tasks["Task ID"], errors="coerce")
    valid_task_ids = (
        task_ids.notna()
        & np.isfinite(task_ids)
        & task_ids.gt(0)
        & task_ids.eq(task_ids.round())
    )
    if not valid_task_ids.all():
        invalid_task_ids = tasks.loc[~valid_task_ids, "Task ID"].tolist()
        raise ValueError(
            f"O*NET 30.2 Task IDs must be positive integers: {invalid_task_ids[:10]}"
        )
    duplicate_task_ids = task_ids.duplicated(keep=False)
    if duplicate_task_ids.any():
        duplicates = tasks.loc[
            duplicate_task_ids,
            ["O*NET-SOC Code", "Task ID", "Title", "Task"],
        ]
        raise ValueError(
            "O*NET 30.2 contains duplicate Task IDs:\n"
            f"{duplicates.head(10).to_string(index=False)}"
        )
    onet_codes = tasks["O*NET-SOC Code"].astype("string")
    valid_onet_codes = onet_codes.str.fullmatch(r"\d{2}-\d{4}\.\d{2}")
    if not valid_onet_codes.all():
        invalid_codes = onet_codes[~valid_onet_codes].drop_duplicates().tolist()
        raise ValueError(
            f"O*NET 30.2 contains malformed O*NET-SOC codes: {invalid_codes[:10]}"
        )
    title_counts = tasks.groupby("Title")["O*NET-SOC Code"].nunique()
    ambiguous_titles = title_counts[title_counts != 1]
    if not ambiguous_titles.empty:
        raise ValueError(
            "O*NET 30.2 titles do not map one-to-one to occupation codes: "
            f"{ambiguous_titles.head(10).to_dict()}"
        )
    code_counts = tasks.groupby("O*NET-SOC Code")["Title"].nunique()
    ambiguous_codes = code_counts[code_counts != 1]
    if not ambiguous_codes.empty:
        raise ValueError(
            "O*NET 30.2 occupation codes do not map one-to-one to titles: "
            f"{ambiguous_codes.head(10).to_dict()}"
        )

    occupations = (
        tasks.groupby(["O*NET-SOC Code", "Title"], as_index=False)
        .agg(econevals_total_task_count=("Task ID", "size"))
        .rename(
            columns={
                "O*NET-SOC Code": "onet_soc_code",
                "Title": "occupation_title",
            }
        )
    )
    if occupations["onet_soc_code"].duplicated().any():
        raise ValueError("O*NET 30.2 aggregation produced duplicate occupation codes")
    return occupations


def attach_onet_codes(
    scores: pd.DataFrame,
    occupations: pd.DataFrame,
) -> pd.DataFrame:
    """Attach O*NET-SOC 2019 codes and recover scored-task counts."""
    native = scores.merge(
        occupations,
        left_on="Title",
        right_on="occupation_title",
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    unmatched = native[native["_merge"] != "both"]
    if not unmatched.empty:
        sample = unmatched[["Title", "occupation_title", "_merge"]].head(10)
        raise ValueError(
            "EconEvals and O*NET 30.2 occupations do not match exactly:\n"
            f"{sample.to_string(index=False)}"
        )

    native = native.drop(columns=["occupation_title", "_merge"]).rename(
        columns={
            "Title": "occupation_title",
            "coverage": "econevals_coverage",
            "beta:interview": "econevals_beta_interview",
            "beta:interview-fillna": "econevals_beta_interview_fillna",
        }
    )
    native["soc_2018"] = native["onet_soc_code"].str[:7]

    scored_task_count = (
        native["econevals_coverage"] * native["econevals_total_task_count"]
    )
    rounded_scored_task_count = scored_task_count.round()
    if not np.allclose(
        scored_task_count,
        rounded_scored_task_count,
        rtol=0,
        atol=1e-9,
    ):
        bad = native.loc[
            ~np.isclose(
                scored_task_count,
                rounded_scored_task_count,
                rtol=0,
                atol=1e-9,
            ),
            ["onet_soc_code", "occupation_title", "econevals_coverage"],
        ]
        raise ValueError(
            "EconEvals coverage does not imply an integer scored-task count:\n"
            f"{bad.head(10).to_string(index=False)}"
        )
    native["econevals_scored_task_count"] = rounded_scored_task_count.astype(int)

    return native[
        [
            "onet_soc_code",
            "occupation_title",
            "soc_2018",
            "econevals_total_task_count",
            "econevals_scored_task_count",
            "econevals_coverage",
            "econevals_beta_interview",
            "econevals_beta_interview_fillna",
        ]
    ].sort_values("onet_soc_code")


def aggregate_to_soc_2018(native: pd.DataFrame) -> pd.DataFrame:
    """Pool O*NET sub-occupation scores using their task denominators."""
    weighted = native.copy()
    weighted["available_score_sum"] = (
        weighted["econevals_beta_interview"] * weighted["econevals_scored_task_count"]
    )
    weighted["zero_filled_score_sum"] = (
        weighted["econevals_beta_interview_fillna"]
        * weighted["econevals_total_task_count"]
    )

    soc = (
        weighted.groupby("soc_2018", as_index=False)
        .agg(
            econevals_onet_occupation_count=("onet_soc_code", "size"),
            econevals_total_task_count=("econevals_total_task_count", "sum"),
            econevals_scored_task_count=("econevals_scored_task_count", "sum"),
            available_score_sum=("available_score_sum", "sum"),
            zero_filled_score_sum=("zero_filled_score_sum", "sum"),
        )
        .sort_values("soc_2018")
    )
    soc["econevals_coverage"] = (
        soc["econevals_scored_task_count"] / soc["econevals_total_task_count"]
    )
    soc["econevals_beta_interview"] = (
        soc["available_score_sum"] / soc["econevals_scored_task_count"]
    )
    soc["econevals_beta_interview_fillna"] = (
        soc["zero_filled_score_sum"] / soc["econevals_total_task_count"]
    )
    soc = soc.drop(columns=["available_score_sum", "zero_filled_score_sum"])

    expected_fillna = soc["econevals_beta_interview"] * soc["econevals_coverage"]
    if not np.allclose(
        soc["econevals_beta_interview_fillna"],
        expected_fillna,
        rtol=0,
        atol=1e-12,
    ):
        raise ValueError("Pooled EconEvals zero-filled scores failed validation")

    return soc


def attach_soc_universe(
    native: pd.DataFrame,
    soc_scores: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach group IDs and expand the distribution panel to the SOC universe."""
    universe = pd.read_csv(SOC_2018_UNIVERSE_INPUT)
    require_columns(
        universe,
        ["soc_2018", "title_2018", "group_id"],
        "SOC 2018 universe",
    )
    if universe["soc_2018"].duplicated().any():
        raise ValueError("SOC 2018 universe contains duplicate occupation codes")

    source_codes = set(soc_scores["soc_2018"])
    universe_codes = set(universe["soc_2018"])
    outside_universe = sorted(source_codes - universe_codes)
    if outside_universe:
        raise ValueError(
            "EconEvals contains six-digit SOC codes outside the repository universe: "
            f"{outside_universe[:20]}"
        )

    native_with_groups = native.merge(
        universe[["soc_2018", "group_id"]],
        on="soc_2018",
        how="left",
        validate="many_to_one",
    )
    if native_with_groups["group_id"].isna().any():
        raise ValueError("Some native EconEvals occupations are missing group IDs")

    panel = universe.merge(
        soc_scores,
        on="soc_2018",
        how="left",
        validate="one_to_one",
    ).sort_values("soc_2018")
    count_columns = [
        "econevals_onet_occupation_count",
        "econevals_total_task_count",
        "econevals_scored_task_count",
    ]
    panel[count_columns] = panel[count_columns].fillna(0).astype(int)

    if len(panel) != len(universe):
        raise ValueError("EconEvals panel does not preserve the SOC 2018 universe")

    return native_with_groups, panel


def write_codebook() -> None:
    """Document the generated EconEvals panels."""
    source_method = (
        "EconEvals simulation-based estimate of the fraction of task time a "
        "current text chatbot could save. Task-level trial medians are assigned "
        "to 0-24%, 25-49%, 50-74%, or 75-100% bins and encoded using midpoint "
        "values 0.12, 0.37, 0.62, and 0.87 before occupation aggregation."
    )
    shared_score_columns = [
        (
            "econevals_total_task_count",
            "Number of O*NET 30.2 task rows underlying the occupation.",
        ),
        (
            "econevals_scored_task_count",
            "Number of underlying tasks with a successful EconEvals exposure "
            "prediction, recovered as source coverage multiplied by total tasks.",
        ),
        (
            "econevals_coverage",
            "Successful scored-task count divided by total task count.",
        ),
        (
            "econevals_beta_interview",
            f"{source_method} This available-task version averages only "
            "successfully scored tasks.",
        ),
        (
            "econevals_beta_interview_fillna",
            f"{source_method} This conservative version assigns failed task "
            "predictions a value of zero before averaging all tasks; it equals "
            "econevals_beta_interview multiplied by econevals_coverage.",
        ),
    ]

    update_codebook(
        OUTPUT_DIR / "codebook.md",
        section="econevals",
        title="EconEvals occupation exposure panels",
        source="pipeline/clean_econevals.py",
        intro=(
            "EconEvals uses O*NET 30.2 (O*NET-SOC 2019, based on SOC 2018). "
            "Source data are joined to O*NET by exact occupation title, then "
            "collapsed to six-digit SOC 2018 with task-count weights. "
            "Crosswalk group IDs are attached from the SOC 2018 universe; they "
            "are not used as source-data merge keys. The canonical SOC panel "
            f"attaches May {DEFAULT_OEWS_YEAR} OEWS employment and wage data using "
            "the same exact-code, "
            "broad-code fallback, and exposure-conditional employment-imputation "
            "rules as the Eloundou et al. panel. Non-default OEWS runs use the "
            "same schema and write to year-tagged files without replacing the "
            "canonical output."
        ),
        files=[
            {
                "name": NATIVE_OUTPUT.name,
                "description": (
                    "Native 923-row O*NET-SOC 2019 occupation panel retaining "
                    "the published EconEvals occupation granularity."
                ),
                "columns": [
                    (
                        "onet_soc_code",
                        "Eight-digit O*NET-SOC 2019 occupation code.",
                    ),
                    ("occupation_title", "O*NET 30.2 occupation title."),
                    (
                        "soc_2018",
                        "Six-digit SOC 2018 parent code derived from onet_soc_code.",
                    ),
                    (
                        "group_id",
                        "Connected-component ID from the repository's bipartite "
                        "SOC 2010-to-2018 crosswalk graph, attached through soc_2018.",
                    ),
                ]
                + shared_score_columns,
            },
            {
                "name": SOC_2018_OUTPUT.name,
                "description": (
                    "867-row SOC 2018 universe with EconEvals scores for 798 "
                    "codes. Native O*NET sub-occupations are pooled using task "
                    "denominators; exposure fields remain NA for the 69 SOC "
                    "occupations without an O*NET 30.2 data-level occupation. "
                    f"Includes May {DEFAULT_OEWS_YEAR} OEWS fields."
                ),
                "columns": [
                    ("soc_2018", "Six-digit SOC 2018 occupation code."),
                    ("title_2018", "SOC 2018 occupation title."),
                    (
                        "group_id",
                        "Connected-component ID from the repository's bipartite "
                        "SOC 2010-to-2018 crosswalk graph.",
                    ),
                    (
                        "econevals_onet_occupation_count",
                        "Number of native O*NET-SOC 2019 data-level occupations "
                        "pooled into the six-digit SOC code; zero when EconEvals "
                        "has no data-level occupation for the code.",
                    ),
                ]
                + shared_score_columns
                + OEWS_CODEBOOK_COLUMNS,
            },
        ],
    )


def main() -> None:
    """Build and save the native and SOC 2018 EconEvals panels."""
    args = parse_args()
    soc_output = get_soc_output_path(args.oews_year, args.output_tag)
    scores = load_econevals()
    occupations = load_onet_occupation_tasks()
    native = attach_onet_codes(scores, occupations)
    soc_scores = aggregate_to_soc_2018(native)
    native, panel = attach_soc_universe(native, soc_scores)
    oews_path = OUTPUT_DIR / "oews" / f"national_M{args.oews_year}_dl.csv"
    oews_lookup = build_soc_2018_oews_lookup(panel, oews_path, logger=log)
    panel = add_oews_to_soc_2018_panel(
        panel,
        oews_lookup,
        "econevals_beta_interview",
        logger=log,
    )

    NATIVE_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    native.to_csv(NATIVE_OUTPUT, index=False)
    panel.to_csv(soc_output, index=False)
    write_codebook()

    log.info(
        "Wrote %s: %d O*NET occupations, %d six-digit SOC codes",
        NATIVE_OUTPUT,
        len(native),
        native["soc_2018"].nunique(),
    )
    log.info(
        "Wrote %s: %d SOC occupations (%d with EconEvals scores)",
        soc_output,
        len(panel),
        panel["econevals_beta_interview"].notna().sum(),
    )


if __name__ == "__main__":
    main()
