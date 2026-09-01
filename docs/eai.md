# EAI Data And Measurement Notes

This document describes the current data sources, build scripts, occupation
universes, exposure measures, and analysis outputs in the repo.

## Source Inventory

### Anthropic Economic Index

Source: Hugging Face dataset for the Anthropic Economic Index.

The repo handles three AEI releases:

- `release_2025_09_15`
- `release_2026_01_15`
- `release_2026_03_24`

Each release has Claude.ai and first-party API files. `pipeline/download_aei.py`
downloads the registered releases into `input/`. `pipeline/clean_aei.py` filters raw
files to `geo_id == "GLOBAL"`, pivots `onet_task::collaboration` values wide,
and writes one cleaned file per release/platform to `output/release_*/`.

The cleaned task-level AEI data use O*NET task text and O*NET-SOC 2010
occupation codes through the O*NET 20.1 task statements.

### OpenAI Signals

Source: [OpenAI Signals data download](https://openai.com/signals/data-download/).

The local OpenAI Signals files live under
`input/oai_260616/data-download-csv`. The OpenAI IWA pipeline uses only:

- `usa_share_of_work_related_messages_by_onet_iwa_month.csv`

The all-U.S.-message IWA file is intentionally excluded. In Signals v1.1, the
work-related file is formally `P(iwa_cleaned | month, work_related)`: among
work-related U.S. messages each month, the fraction classified to each O*NET
IWA category. Work-relatedness and IWA are prompt-based model annotations, not
observed occupations or self-reported attributes.

The release is a privacy-protected, day-weighted sample of 300,000 consumer
messages per month sent by accounts with a declared age of at least 18. It
excludes enterprise messages, users who deleted their accounts or opted out of
training use, and Codex, so it likely understates business use. IWA shares are
differentially private proportions in `[0, 1]` rounded to five decimal places.
Rare IWA labels are grouped into `Other IWA` for privacy and robustness. The
panel covers 21 months, from `2024-07-01` through `2026-03-01`.

`config/openai_iwa_sources.json` pins the Signals v1.1 release URL, coverage
window, exact source files, file sizes, and SHA-256 hashes, as well as the
O*NET mapping, SOC universe, and OEWS input hashes. The build rejects files
whose schema, keys, dates, label coverage, precision, ranges, monthly totals,
size, or checksum differs from that contract and writes the active inputs to
`output/openai_iwa_oews/provenance.json`.

### O*NET 20.1

`pipeline/convert_onet.py` converts the O*NET 20.1 task statements workbook to
`output/onet/task_statements.csv`. The AEI task-level pipeline uses these task
statements and truncates 8-digit O*NET-SOC 2010 codes to six-digit SOC 2010
codes when aggregating to occupations.

### O*NET 30.2

`pipeline/build_iwa_onet_mapping.py` reads local O*NET 30.2 Excel files in
`input/db_30_2_excel/` and the local O*NET 30.2 data dictionary PDF. It builds
IWA-to-occupation mappings through:

`IWA Reference -> DWA Reference -> Tasks to DWAs -> O*NET-SOC Code`

O*NET 30.2 uses O*NET-SOC 2019, which is based on the 2018 SOC taxonomy. The
OpenAI IWA/OEWS pipeline therefore collapses O*NET-SOC codes to six-digit SOC
2018 codes before merging OEWS.

### OEWS

`pipeline/convert_oews.py` converts local OEWS Excel files to lowercase CSVs under
`output/oews/`. The repo currently has national OEWS files for 2019 through
2024, plus the May 2024 all-data file. `pipeline/panel.py` stacks the 2021-2024
national files into `output/oews_panel.csv` with a balanced-panel indicator.

Important year distinction:

- `pipeline/occupational_characteristics.py` defaults to May 2022 OEWS.
- `occupational_characteristics.py --oews-year 2024 --aei-only` writes the
  2024-tagged AEI/OEWS panel used by the net automation wage analysis.
- `pipeline/build_openai_iwa_oews.py` defaults to May 2024 OEWS.
- `analysis/openai_iwa_wages.py` reads and validates the explicit `oews_year`
  carried by its input. `analysis/net_automation_wages.py` uses a 2024
  OEWS-based input by default.

### SOC Crosswalk

`pipeline/build_crosswalk.py` writes:

- `output/onet/soc_crosswalk_edges.csv`
- `output/onet/soc_2010_to_group.csv`
- `output/onet/soc_2018_to_group.csv`

The direct edge file is used for OEWS allocation between SOC 2018 and SOC 2010.
The group files are connected components of the bipartite SOC 2010/SOC 2018
crosswalk graph and are used as harmonized occupation-group identifiers and
diagnostics. Employment allocation uses direct edges, not connected-component
totals.

### Eloundou Et Al.

`pipeline/download_eloundou.py` downloads `input/eloundou_occ_level.csv` from
the GPTs-are-GPTs repository.
`pipeline/occupational_characteristics.py` reads `input/eloundou_occ_level.csv`, collapses
numeric exposure columns to six-digit SOC 2018, and merges them onto the SOC
2018 universe.

### EconEvals

Source: the final merged `occ_scores.xlsx` workbook in the
`EconEvals/EconEvalsIntermediate` Hugging Face dataset.

`pipeline/download_econevals.py` downloads the workbook to
`input/econevals_occ_scores.xlsx` from a pinned dataset revision and verifies
the file's SHA-256 checksum. `pipeline/clean_econevals.py` joins its 923
occupation titles one-to-one to O*NET 30.2 occupation codes, recovers the task
denominators underlying source coverage, and writes native O*NET-SOC 2019 and
six-digit SOC 2018 panels.

EconEvals estimates the share of task time a current text chatbot could save.
For each task, the median across available simulation trials is assigned to one
of four ranges (0-24%, 25-49%, 50-74%, or 75-100%) and encoded with the midpoint
0.12, 0.37, 0.62, or 0.87. The published occupation score is the mean of these
task midpoint values, not the mean of the raw continuous trial medians.

## Occupation Universes

The current generated outputs use three related occupation universes:

- SOC 2018: 867 detailed occupations from `output/onet/soc_2018_to_group.csv`.
- SOC 2010: 840 detailed occupations from `output/onet/soc_2010_to_group.csv`.
- O*NET-SOC 30.2: 923 O*NET-SOC occupation identifiers in the O*NET 30.2 task
  statements.

Broad SOC codes ending in `0` are excluded from the SOC 2010 and SOC 2018
universes. When OEWS reports a broad code that corresponds to multiple detailed
SOC 2018 occupations, the scripts split employment equally across those detailed
occupations and assign the reported wage values to each split detailed row.

## Build Order

A typical rebuild order is:

```bash
uv run pipeline/convert_onet.py
uv run pipeline/build_crosswalk.py
uv run pipeline/convert_oews.py
uv run pipeline/download_aei.py
uv run pipeline/download_eloundou.py
uv run pipeline/download_econevals.py
uv run pipeline/clean_aei.py
uv run pipeline/clean_econevals.py
uv run pipeline/panel.py
uv run pipeline/occupational_characteristics.py
uv run pipeline/occupational_characteristics.py --oews-year 2024 --aei-only
uv run pipeline/build_iwa_onet_mapping.py
uv run pipeline/build_openai_iwa_oews.py
uv run analysis/net_automation_wages.py
uv run analysis/openai_iwa_wages.py
uv run analysis/cross_release_correlation.py
```

Some raw inputs are local and ignored by git. The build scripts expect those
inputs to already exist in `input/`.

## Occupational Characteristics Pipeline

Script: `pipeline/occupational_characteristics.py`

Default command:

```bash
uv run pipeline/occupational_characteristics.py
```

The script creates three main panels.

### Eloundou SOC 2018 Panel

Output: `output/occupations_eloundou_et_al.csv`

Current shape: 867 rows.

The script takes the SOC 2018 universe, merges Eloundou et al. numeric exposure
columns by six-digit SOC 2018, and merges OEWS employment and wage fields. OEWS
matching uses exact detailed SOC 2018 matches first and broad-code matching
second. Missing OEWS employment is imputed only for occupations with nonmissing
Eloundou exposure values.

### EconEvals SOC 2018 Panel

Outputs:

- `output/econevals_onet_soc_occupation_scores.csv`: 923 native O*NET-SOC 2019
  occupations.
- `output/occupations_econevals.csv`: the complete 867-row SOC 2018 universe,
  with EconEvals scores for 798 codes and missing exposure for the remaining 69.

The native source is joined to O*NET 30.2 by exact occupation title. Each native
row receives its eight-digit O*NET-SOC code, six-digit SOC 2018 parent, task
count, and crosswalk `group_id`. Source attachment does not merge on `group_id`.

When multiple O*NET data-level occupations collapse to one six-digit SOC 2018
code, the pipeline pools their scores using the underlying task denominators:

- `econevals_coverage` is total successfully scored tasks divided by total
  tasks.
- `econevals_beta_interview` is weighted by successfully scored task counts.
- `econevals_beta_interview_fillna` is weighted by total task counts and treats
  failed task predictions as zero. It equals
  `econevals_beta_interview * econevals_coverage`.

The six-digit SOC panel also receives OEWS employment and wage fields using the
same exact SOC 2018 matching, trailing-zero broad-code fallback, and
exposure-conditional median employment imputation as the Eloundou et al. panel.
The default unsuffixed output uses May 2022 OEWS. A different vintage can be
built with `--oews-year`; unless `--output-tag` is supplied, non-default runs are
written as `occupations_econevals_oews_<year>.csv`. The native 923-row output
does not receive OEWS fields because it retains O*NET sub-occupation granularity.

### AEI Task SOC 2010 Panel

Outputs:

- `output/occupations_aei.csv`
- `output/occupations_aei_oews_2024.csv`

Current shape: 840 rows for each panel.

The script loads cleaned AEI task files across releases and platforms, computes
automation counts as `directive_count + feedback_loop_count`, computes
augmentation counts as `validation_count + task_iteration_count + learning_count`,
and sums task counts across registered releases.

AEI task counts are merged onto O*NET 20.1 task-occupation pairs. Missing AEI
tasks are filled with zero, which means an O*NET task with no observed AEI usage
is treated as zero usage rather than dropped.

Shared task counts are apportioned across SOC 2010 occupations in two ways:

- Equal weights across all occupations linked to the task.
- Employment weights using allocated-or-imputed OEWS employment.

OEWS starts at SOC 2018. For this SOC 2010 panel, OEWS employment is allocated
from SOC 2018 to SOC 2010 by equal-splitting each SOC 2018 occupation across its
direct crosswalk edges. The resulting `oews_tot_emp_allocated` is therefore a
modeled allocation, not a directly observed OEWS occupation count.

The script also adds employment-normalized versions of the employment-weighted
AEI counts. Zero employment is recoded to missing before per-capita division.

### AEI Occupation Automation/Augmentation Panel

Output: `output/occupations_aei_auto_aug_2025_03_27.csv`

Current shape: 840 rows.

The current unsuffixed output is generated by the default
`pipeline/occupational_characteristics.py` run, so it uses May 2022 OEWS. Running the
script with a non-default OEWS year and without `--aei-only` would write a
year-tagged variant.

This panel reads `input/aei_occupation_automation_augmentation_data.csv`. Because
that file contains occupation-level ratios rather than additive task counts, the
script collapses 8-digit O*NET-SOC rows to six-digit SOC 2010 using
`pct_occ_scaled` as the weighting variable for the automation and augmentation
ratios. Occupations with O*NET tasks but no row in the AEI occupation release are
zero-recoded.

## O*NET 30.2 IWA Mapping

Script: `pipeline/build_iwa_onet_mapping.py`

Command:

```bash
uv run pipeline/build_iwa_onet_mapping.py
```

Core outputs:

- `output/onet/iwa_mapping/iwa_to_onet_soc_via_tasks.csv`
- `output/onet/iwa_mapping/iwa_to_onet_soc_via_tasks_detail.csv`
- `output/onet/iwa_mapping/iwa_occupation_links.csv`
- `output/onet/iwa_mapping/iwa_occupation_counts.csv`
- `output/onet/iwa_mapping/occupation_iwa_counts.csv`
- `output/onet/iwa_mapping/iwa_weight_summary.csv`
- `output/onet/iwa_mapping/iwa_weight_correlations.csv`
- `output/onet/iwa_mapping/iwa_weight_correlations_pearson_matrix.csv`
- `output/onet/iwa_mapping/iwa_weight_correlations_spearman_matrix.csv`
- `output/onet/iwa_mapping/iwa_weight_scatter.png`
- `output/onet/iwa_mapping/iwa_weight_correlation_heatmap.png`
- `output/onet/iwa_mapping/iwa_onet_mapping_report.md`

Current mapping counts:

- 332 IWAs.
- 2,087 DWAs.
- 23,850 task-to-DWA-to-IWA detail rows.
- 15,285 IWA/O*NET-SOC occupation pairs.
- 923 O*NET-SOC occupations.

The compact link table `iwa_occupation_links.csv` is one row per
IWA/O*NET-SOC occupation link. It includes:

- `link_dwa_count`: number of distinct DWAs connecting the IWA and occupation.
- `iwa_count_for_occupation`: number of distinct IWAs linked to the occupation.
- `occupation_count_for_iwa`: number of distinct occupations linked to the IWA.
- Task, DWA, core-task, supplemental-task, and unclassified-task diagnostics.

The script also writes normalized within-IWA weight columns based on task and
DWA link counts. These are diagnostics for future apportionment work. They are
not the active OpenAI exposure outputs.

## OpenAI IWA To OEWS Occupation Measures

Script: `pipeline/build_openai_iwa_oews.py`

Command:

```bash
uv run pipeline/build_openai_iwa_oews.py
```

The script combines:

- OpenAI monthly work-related U.S. message IWA shares.
- O*NET 30.2 IWA-to-occupation links.
- May 2024 OEWS employment and wage data.
- The SOC 2018 universe and crosswalk groups.

### Method

1. Collapse the O*NET 30.2 IWA mapping to one row per `iwa_id` by six-digit
   `soc_2018`.
2. Merge May 2024 OEWS to SOC 2018 using exact SOC matches plus the repo's
   shared simple trailing-zero broad-code fallback in `eai/oews.py`. This does
   not allocate every OEWS aggregate reporting code to SOC 2018 child
   occupations; for example, `25-2052` is not split across `25-2055` and
   `25-2056`. Adding an official hybrid-aggregate-to-SOC crosswalk would be a
   repo-wide OEWS enhancement, not an OpenAI-only exception.
3. Impute missing linked SOC 2018 employment to the median employment among
   unique linked SOC 2018 occupations with OEWS employment. The current
   imputation value is 43,105.
4. Within each IWA, compute
   `employment_weight_within_iwa = oews_tot_emp_imputed / sum(oews_tot_emp_imputed)`.
5. Allocate each OpenAI IWA/month share to linked SOC 2018 occupations using
   that employment weight.
6. Sum across IWAs to create SOC 2018 monthly measures.
7. Average across months to create the SOC 2018 mean summary.
8. Divide the mean occupation share by `oews_tot_emp_imputed` to create
   `mean_us_work_related_messages_iwa_share_pc` on a per-worker scale. Zero
   employment is recoded to missing before division.

No alternate OpenAI exposure outputs are implemented. The report includes
sensitivity diagnostics comparing employment apportionment with equal allocation
and link-count allocations, but those diagnostics are not saved as alternate
exposure files.

### OpenAI Measure

The only measure is `us_work_related_messages_iwa_share`, the monthly IWA share
among messages classified as work-related within the U.S. consumer-message
sample. The mean summary stores it as
`mean_us_work_related_messages_iwa_share` and stores its employment-normalized
counterpart as `mean_us_work_related_messages_iwa_share_pc`. The pipeline does
not attempt to derive a non-work series: the released work-related marginal is
global while the IWA distributions are U.S.-specific, so subtraction would mix
populations.

### Coverage And Interpretation

Current generated outputs cover 867 SOC 2018 occupations and 21 months
(`2024-07-01` through `2026-03-01`).

OpenAI's `Other IWA` privacy-and-robustness bucket is intentionally left
unallocated because it does not identify a specific O*NET IWA. The summed
occupation-level mean work-related share is therefore about 0.9842 rather than
one.

The output retains all 867 SOC 2018 occupations, but exposure is missing when
no separately released IWA can contribute. The following columns preserve the
reason:

- `onet_iwa_count` and `has_onet_iwa_mapping`: whether the occupation has any
  link in the O*NET 30.2 task-DWA-IWA mapping.
- `released_iwa_count` and `has_released_iwa_coverage`: whether any linked IWA
  appears separately in the OpenAI release.
- `missing_exposure_reason`: `no_onet_iwa_links`, `no_released_iwa_links`, or blank
  when separately released IWA coverage exists.

In the pinned release, 69 occupations have no O*NET IWA links at all. Another
two (`47-5051` and `53-7031`) have O*NET IWA links, but only to labels that are
not separately released (rare labels are grouped into `Other IWA`). Thus these
71 exposures are missing because occupation-specific usage is not estimable
from the released labels. Forty-nine of the 71 have OEWS wages, but they do not
enter the wage correlations without an exposure estimate. The remaining 796
occupations have at least one separately released IWA link. Numeric zero is
reserved for a covered occupation whose released mapped IWAs contribute zero.

This treatment matches the EconEvals convention of retaining missing exposure
outside the scored or released support. AEI zero-fills absent released task
usage within its defined task mapping; that is not treated as evidence that an
occupation without an estimable OpenAI IWA mapping has zero usage.

The measurement is sensitive to the apportionment assumption. Current report
diagnostics use the 796 occupations with released-IWA coverage. The
employment-vs-diagnostic Spearman correlations are about 0.78 to 0.79 and the
Pearson correlations are about 0.46 to 0.53, so the level of the occupation
exposure measure remains meaningfully affected by the allocation rule.

### Outputs

- `output/openai_iwa_oews/iwa_soc2018_employment_links.csv`: static IWA by SOC
  2018 link table with employment weights.
- `output/openai_iwa_oews/openai_iwa_month.csv`: stacked OpenAI IWA/month data
  with mapping coverage fields.
- `output/openai_iwa_oews/openai_iwa_soc2018_month_panel.csv`: IWA by SOC 2018
  by month link panel.
- `output/openai_iwa_oews/openai_soc2018_month_summary.csv`: SOC 2018 by month
  work-related summary, 18,207 rows.
- `output/openai_iwa_oews/openai_soc2018_mean_summary.csv`: SOC 2018 mean
  summary with raw and per-worker (`_pc`) measures, 867 rows.
- `distribution/occupations_openai.csv`: committed clean-checkout copy of the
  SOC 2018 mean summary for distribution. It retains the work-related-only
  measure, all 867 occupations, and the 796-covered/71-missing exposure
  contract.
- `output/openai_iwa_oews/openai_iwa_unmatched.csv`: currently the unallocated
  `Other IWA` rows.
- `output/openai_iwa_oews/openai_iwa_oews_month_checks.csv`: month-level source,
  mapped, unmatched, and apportioned share checks.
- `output/openai_iwa_oews/openai_iwa_oews_weight_checks.csv`: IWA/month weight
  and allocation checks.
- `output/openai_iwa_oews/iwa_openai_oews_report.md`: method, coverage, checks,
  zero counts, and apportionment-sensitivity diagnostics.
- `output/openai_iwa_oews/provenance.json`: machine-readable pinned source and
  dependency provenance for the generated artifacts.

## Wage Analyses

### AEI Net Automation And Wages

Script: `analysis/net_automation_wages.py`

Default input: `output/occupations_aei_oews_2024.csv`

The script computes net automation usage as employment-weighted automation usage
minus employment-weighted augmentation usage, using the per-capita AEI columns.
It then compares net automation usage with May 2024 OEWS annual mean wages.

Outputs:

- `output/net_automation_wages/occupation_net_automation_usage.csv`
- `output/net_automation_wages/net_automation_wage_correlations.csv`
- `output/net_automation_wages/figures/`

Correlations are reported both on all occupations with wage/employment data and
on nonzero net-usage occupations. Usage columns are winsorized at p1/p99 for the
correlation and plotting outputs. Weighted correlations use
`oews_tot_emp_imputed`.

### OpenAI IWA Usage And Wages

Script: `analysis/openai_iwa_wages.py`

Default input: `output/openai_iwa_oews/openai_soc2018_mean_summary.csv`

The script reads the work-related OpenAI mean-share column and compares it with
OEWS annual mean wages. It validates the input's explicit `oews_year` and uses
that year in the output panel, report, codebook, and figure labels. It reports:

- `Mean apportioned share`: the monthly IWA-to-SOC 2018 usage share averaged
  across months.
- `Mean apportioned share per million workers`: the mean share divided by
  imputed OEWS employment and multiplied by one million. The analysis derives
  this by multiplying the canonical `_pc` field by one million and validates
  that `_pc` equals the raw share divided by employment.

Both variants are useful but answer different questions. The raw apportioned
share reflects the occupation's share of allocated OpenAI IWA usage. The
per-million-worker measure asks how concentrated that allocated usage is relative
to occupation employment.

Outputs:

- `output/openai_iwa_wages/openai_usage_wage_analysis_panel.csv`
- `output/openai_iwa_wages/openai_usage_wage_correlations.csv`
- `output/openai_iwa_wages/winsor_bounds.csv`
- `output/openai_iwa_wages/openai_usage_wage_report.md`
- `output/openai_iwa_wages/figures/`

Zero employment is recoded to missing before per-worker division. Current
generated data have no zero imputed-employment occupations.

## AEI Cross-Release Analysis

Script: `analysis/cross_release_correlation.py`

Command:

```bash
uv run analysis/cross_release_correlation.py
```

The script builds task- and occupation-level panels comparing AEI task counts
across releases and platforms.

Task-level output:

- `output/cross_release_panel_task.csv`: 18,428 task rows.

Occupation-level output:

- `output/cross_release_panel_occupation.csv`: 974 O*NET-SOC occupation rows.

For occupation-level comparisons, task counts are allocated equally across all
O*NET-SOC occupations sharing the task. For each task, weights sum to one, so
total task counts are preserved when moving to occupations.

The current script writes extensive-margin tables, Pearson/Spearman
correlations, and scatter plots under:

- `output/cross_release/task/`
- `output/cross_release/occupation/`

The current comparisons are:

- January 2026 vs March 2026 within API and Claude.ai.
- API vs Claude.ai within each release.
- API vs Claude.ai pooled across releases.

## Codebooks

Every output directory has a `codebook.md` with variable definitions for the
files it contains. Codebooks are generated by the pipeline and analysis
scripts themselves (via `eai/codebook.py`), so they stay in sync with the
code: edit the definitions in the generating script, not in the codebook
files.

One scale caveat worth knowing: the `_pc` per-capita columns in both the AEI
and OpenAI occupation panels are per worker. The OpenAI wage analysis also
reports `mean_share_per_million_workers`, which is the OpenAI `_pc` measure
multiplied by one million. The codebooks state this on each affected column.

## Output And Git Hygiene

The repo keeps raw source downloads out of version control where possible.
`input/.gitignore` excludes local data drops such as the O*NET 30.2 folder,
the OpenAI Signals release folder, and downloaded AEI release files (except
each release's `metadata.json`).

Generated outputs are ignored by default. `output/.gitignore` allowlists a
small set of committed review artifacts — crosswalk tables, small IWA-mapping
outputs, wage-analysis outputs, the OpenAI mean summary, and every
`codebook.md` — plus the OpenAI input `provenance.json` — so they are available
from a clean checkout without running Python. User-facing occupation CSVs are
committed under `distribution/` and
synced from the generated `output/` files with
`uv run python pipeline/sync_distribution.py`. Run
`uv run python pipeline/sync_distribution.py --check` after regenerating all
source outputs to verify the full distribution set. Some older generated
sources are absent from a clean checkout; there, verify the committed OpenAI
source/copy pair with
`uv run python pipeline/sync_distribution.py --check --only occupations_openai.csv`.
Large regenerable tables (the multi-megabyte IWA mapping link/audit CSVs) are
not committed; rebuild them with the commands above.

The downloaded `input/econevals_occ_scores.xlsx` workbook is ignored and can be
recreated with `pipeline/download_econevals.py`. The user-facing
`distribution/occupations_econevals.csv` file is committed and synced from its
generated `output/` counterpart.

When regenerating outputs, check the resulting diff before committing. Many
outputs contain dates, figures, or generated report text.

## Outstanding Measurement Questions

- The OpenAI `Other IWA` bucket is unallocated. This is preferable to assigning a
  privacy bucket to occupations without an identified IWA, but it means the
  occupation-level OpenAI shares sum to mapped released-IWA usage rather than the
  full OpenAI source total.
- Exposure is missing for `no_onet_iwa_links` and `no_released_iwa_links`;
  these are not observed zero usage. Downstream analysis samples require
  `has_released_iwa_coverage` and a numeric exposure.
- Employment apportionment is the only active OpenAI IWA allocation rule. The
  sensitivity diagnostics should be revisited before treating levels as
  production measures.
- OEWS matching in the OpenAI IWA pipeline uses the shared `eai/oews.py` exact
  SOC matches plus simple trailing-zero broad-code fallback. It does not use
  the SOC 2010 to SOC 2018 crosswalk or `group_id` to allocate other OEWS
  aggregate reporting codes, so known aggregates such as `25-2052` remain
  unmatched to `25-2055` and `25-2056` and are handled by median employment
  imputation. A robust hybrid-code crosswalk should be implemented consistently
  for every consumer of the shared OEWS lookup; this is tracked in
  [issue #49](https://github.com/connachermurphy/eai/issues/49).
- SOC 2010 and SOC 2018 panels are not directly interchangeable. Use `group_id`
  for harmonized grouping and diagnostics, but do not treat connected components
  as the employment-allocation rule.
