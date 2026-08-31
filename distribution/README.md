# Distribution Files

This directory contains the CSV files intended for distribution from a clean
checkout. They are copied from generated outputs in `output/` so `output/` can
remain a generated working directory.

Included files:

- `occupations_aei.csv`
- `occupations_econevals.csv`
- `occupations_eloundou_et_al.csv`
- `occupations_aei_auto_aug_2025_03_27.csv`
- `occupations_openai.csv`: work-related U.S. OpenAI Signals IWA exposure by
  SOC 2018 occupation, including raw and per-worker (`_pc`) measures,
  released-IWA coverage, and missing-exposure fields. This is a byte-identical
  copy of
  [`openai_soc2018_mean_summary.csv`](../output/openai_iwa_oews/openai_soc2018_mean_summary.csv);
  see its [column definitions](../output/openai_iwa_oews/codebook.md#openai_soc2018_mean_summarycsv)
  and [pinned source provenance](../output/openai_iwa_oews/provenance.json).

After regenerating the source outputs, update these copies with:

```bash
uv run python pipeline/sync_distribution.py
```

To verify all committed copies after generating all of their source outputs:

```bash
uv run python pipeline/sync_distribution.py --check
```

Some older generated `output/` sources are not committed, so the unrestricted
check requires those outputs to have been regenerated. In a clean checkout,
verify the committed OpenAI source/copy pair with:

```bash
uv run python pipeline/sync_distribution.py --check --only occupations_openai.csv
```
