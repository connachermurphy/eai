# eai

Combining data sources related to the economics of AI, occupational tasks,
employment, wages, and usage/exposure measures.

## Repository Layout

- `pipeline/`: data download, conversion, and build scripts, run in the order
  shown below.
- `analysis/`: analysis scripts that consume the built panels.
- `eai/`: shared package code (AEI loading, plotting, logging, codebook
  writing).
- `input/`: raw source data. Large or re-downloadable files are gitignored.
- `output/`: generated data, figures, and reports. Ignored by default, with a
  small allowlist of committed review artifacts (see File Storage below).
- `docs/eai.md`: detailed data and measurement notes.

## Data Sources

- Anthropic Economic Index (AEI): task-level usage releases from Hugging Face.
  The repo currently handles September 2025, January 2026, and March 2026
  releases for both Claude.ai and first-party API.
- [OpenAI Signals v1.1](https://openai.com/signals/data-download/): the pipeline
  uses the monthly O*NET IWA shares among
  work-related U.S. consumer messages in
  `input/oai_260616/data-download-csv`. The all-message series is intentionally
  excluded. Exact source and dependency hashes are pinned in
  `config/openai_iwa_sources.json`.
- O*NET 20.1 task statements: used for the AEI task-to-occupation pipeline.
- O*NET 30.2 database: used for Intermediate Work Activity (IWA), Detailed Work
  Activity (DWA), and task-to-DWA mappings.
- SOC 2010 to SOC 2018 crosswalk: used to build direct crosswalk edges and
  connected-component occupation groups.
- OEWS national files: converted CSVs under `output/oews`. The older
  occupational-characteristics outputs default to May 2022 OEWS; newer wage and
  OpenAI apportionment analyses use May 2024 OEWS.
- Eloundou et al. occupation-level exposure data from "GPTs are GPTs".
- EconEvals simulation-based occupation exposure estimates. The source uses
  O*NET 30.2 occupation titles and estimates the share of task time that a
  current text chatbot could save.

## Main Commands

Use `uv` for Python scripts. A full rebuild, in dependency order:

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
```

Build the main occupational-characteristics panels:

```bash
uv run pipeline/occupational_characteristics.py
uv run pipeline/occupational_characteristics.py --oews-year 2024 --aei-only
```

Build the O*NET 30.2 IWA mapping and the OpenAI IWA/OEWS occupation measures:

```bash
uv run pipeline/build_iwa_onet_mapping.py
uv run pipeline/build_openai_iwa_oews.py
```

Run analysis scripts:

```bash
uv run analysis/net_automation_wages.py
uv run analysis/openai_iwa_wages.py
uv run analysis/cross_release_correlation.py
```

Verify that the committed OpenAI review artifacts contain only the work-related
Signals series and pass provenance, coverage, allocation, and downstream
freshness checks:

```bash
uv run python pipeline/check_openai_outputs.py
uv run python -m unittest discover -s tests
```

## Codebooks

Every output directory contains a `codebook.md` documenting the variables in
its generated files. The codebooks are written by the generating scripts
themselves (via `eai/codebook.py`) each time they run, so they stay in sync
with the code. To change a definition, edit the generating script, not the
codebook file.

## Key Outputs

### Distribution Files (`distribution/`)

These CSVs are committed as the user-facing distribution set and synced from
the generated files in `output/`:

- `distribution/occupations_aei.csv`
- `distribution/occupations_econevals.csv`
- `distribution/occupations_eloundou_et_al.csv`
- `distribution/occupations_aei_auto_aug_2025_03_27.csv`
- `distribution/occupations_openai.csv`: work-related U.S. OpenAI Signals IWA
  exposure by SOC 2018 occupation, including raw and per-worker (`_pc`)
  measures, released-IWA coverage, and missing-exposure fields.

After regenerating all source outputs, run
`uv run python pipeline/sync_distribution.py` to refresh the distribution set,
or `uv run python pipeline/sync_distribution.py --check` to verify it. Some
older generated sources are absent from a clean checkout; there, verify the
committed OpenAI source/copy pair with
`uv run python pipeline/sync_distribution.py --check --only occupations_openai.csv`.

### Occupational Characteristics (`output/`, see `output/codebook.md`)

- `output/occupations_eloundou_et_al.csv`: SOC 2018 panel with Eloundou et al.
  exposure scores and OEWS fields.
- `output/occupations_econevals.csv`: SOC 2018 panel with task-count-pooled
  EconEvals exposure estimates, source coverage fields, and May 2022 OEWS
  employment and wage fields. As with the Eloundou panel, OEWS uses exact SOC
  matches, a broad-code fallback, and flagged median employment imputation.
- `output/econevals_onet_soc_occupation_scores.csv`: native 923-row O*NET-SOC
  2019 EconEvals panel used to build the six-digit SOC 2018 output.
- `output/occupations_aei.csv`: SOC 2010 panel with AEI task, automation, and
  augmentation counts apportioned by equal and employment weights. This default
  output uses May 2022 OEWS.
- `output/occupations_aei_oews_2024.csv`: same AEI task panel rebuilt with May
  2024 OEWS for wage analysis.
- `output/occupations_aei_auto_aug_2025_03_27.csv`: SOC 2010 panel using the
  AEI occupation-level automation/augmentation release. The current unsuffixed
  file is from the default May 2022 OEWS run; use `--oews-year`/`--output-tag`
  to write year-tagged variants.

### O*NET IWA Mapping (`output/onet/iwa_mapping/`, see its `codebook.md`)

- `iwa_to_onet_soc_via_tasks.csv`: IWA to O*NET-SOC 2019 mapping via
  `IWA Reference -> DWA Reference -> Tasks to DWAs` (not committed; rebuild
  with `pipeline/build_iwa_onet_mapping.py`).
- `iwa_to_onet_soc_via_tasks_detail.csv`: task-DWA-IWA audit table (not
  committed).
- `iwa_occupation_links.csv`: slim IWA-occupation edge table with DWA counts,
  task counts, and IWA/occupation coverage counts (not committed).
- `iwa_occupation_counts.csv` and `occupation_iwa_counts.csv`: coverage
  summaries from both sides of the link table.
- `iwa_weight_*.csv` and `iwa_weight_*.png`: diagnostic summaries and
  correlations for possible within-IWA link weights.
- `iwa_onet_mapping_report.md`: mapping method, validation checks, coverage,
  and weight-correlation diagnostics.

### OpenAI IWA/OEWS Occupation Measures (`output/openai_iwa_oews/`, see its `codebook.md`)

- `iwa_soc2018_employment_links.csv`: static IWA by SOC 2018 link table with
  OEWS employment weights. O*NET-SOC 2019 codes are collapsed to six-digit SOC
  2018 for this merge.
- `openai_iwa_month.csv`: stacked OpenAI IWA/month data with mapping coverage
  fields.
- `openai_iwa_soc2018_month_panel.csv`: IWA by SOC 2018 by month link panel.
- `openai_soc2018_month_summary.csv`: SOC 2018 by month panel with
  employment-apportioned OpenAI IWA shares.
- `openai_soc2018_mean_summary.csv`: one row per SOC 2018 occupation, with mean
  work-related OpenAI IWA shares across all available months, per-worker `_pc`
  values, and explicit IWA mapping/released-label coverage flags (committed).
- `openai_iwa_unmatched.csv`: unallocated OpenAI IWA rows, currently the
  `Other IWA` privacy bucket (committed review artifact).
- `openai_iwa_oews_month_checks.csv` and `openai_iwa_oews_weight_checks.csv`:
  allocation validation tables. The compact month checks are committed; the
  larger IWA-level weight checks remain regenerable.
- `iwa_openai_oews_report.md`: committed source coverage, allocation checks,
  zero-usage counts, and apportionment-sensitivity diagnostics.
- `provenance.json`: committed machine-readable source versions, file sizes,
  and SHA-256 hashes for the direct inputs.

### Wage And Cross-Release Analyses

- `output/net_automation_wages/` (committed, see its `codebook.md`):
  `occupation_net_automation_usage.csv`, `net_automation_wage_correlations.csv`,
  and `figures/` — wage correlations and figures for AEI net automation usage
  using the 2024 OEWS panel.
- `output/openai_iwa_wages/` (committed, see its `codebook.md`):
  `openai_usage_wage_analysis_panel.csv`, `openai_usage_wage_correlations.csv`,
  `winsor_bounds.csv`, `openai_usage_wage_report.md`, and `figures/` — wage
  correlations and figures for OpenAI IWA occupation usage, including both raw
  apportioned share and per-million-worker variants.
- `output/cross_release_panel_task.csv` and
  `output/cross_release_panel_occupation.csv`: AEI cross-release panels
  (documented in `output/codebook.md`).
- `output/cross_release/task/` and `output/cross_release/occupation/`: task-
  and occupation-level cross-release comparison tables and figures (see
  `output/cross_release/codebook.md`).

## File Storage

Generated outputs are ignored by default; `output/.gitignore` allowlists a
small set of committed review artifacts (crosswalk tables, small IWA-mapping
outputs, wage-analysis outputs, the OpenAI mean summary and compact allocation
audits, and every `codebook.md`) so they are available from a clean checkout
without running Python. User-facing occupation CSVs are committed under
`distribution/` and
synced from `output/` with `uv run python pipeline/sync_distribution.py`. Large
regenerable tables — the multi-megabyte IWA mapping link and audit CSVs — are
not committed; rebuild them with `uv run python pipeline/build_iwa_onet_mapping.py`.

## Method Notes

- OEWS uses SOC 2018. AEI task outputs are built on O*NET-SOC 2010, so the repo
  allocates OEWS employment from SOC 2018 to SOC 2010 across direct crosswalk
  edges.
- O*NET 30.2 is O*NET-SOC 2019, which is based on SOC 2018. The OpenAI IWA
  pipeline collapses O*NET-SOC codes to six-digit SOC 2018 codes before merging
  OEWS. The OEWS merge uses exact SOC matches plus a simple trailing-zero
  broad-code fallback; it does not allocate other reported aggregate codes such
  as `25-2052` to SOC 2018 child occupations.
- EconEvals titles join one-to-one to the 923 O*NET 30.2 data-level occupation
  codes. These collapse to 798 six-digit SOC 2018 codes. When multiple O*NET
  sub-occupations share a six-digit code, the available-case and zero-filled
  scores are pooled using their scored-task and total-task denominators,
  respectively. OEWS is then attached directly on SOC 2018 using the same rules
  as the Eloundou output. `group_id` is attached from the SOC 2018 universe and
  is not a source-data merge key.
- OpenAI IWA shares are allocated to occupations by employment within each IWA.
  Link-count columns are retained as diagnostics, but no alternate OpenAI
  exposure outputs are produced.
- The OpenAI `Other IWA` privacy bucket is not allocated to occupations because
  it does not identify a specific O*NET IWA.
- Full-universe output rows with no separately released IWA support retain
  occupation metadata but have missing exposure. `has_onet_iwa_mapping`,
  `has_released_iwa_coverage`, and `missing_exposure_reason` explain whether
  the gap is the O*NET mapping or OpenAI's released-label coverage. Numeric
  zero is reserved for occupations with released-IWA coverage.
- Missing OEWS employment is imputed with the median across occupations before
  employment weighting; imputed rows are flagged with `oews_emp_was_imputed`.
- Scale caveat: `_pc` columns in the AEI occupation panels are per worker,
  as is `mean_us_work_related_messages_iwa_share_pc` in the OpenAI occupation
  panel. The OpenAI wage analysis rescales that value to
  `mean_share_per_million_workers` for readability.

More detail is in `docs/eai.md`.

## Development

Lint and format:

```bash
uvx ruff check .
uvx ruff format --check .
```

Auto-format:

```bash
uvx ruff format .
```
