# OpenAI IWA Usage and OEWS Wages

Input panel: `output/openai_iwa_oews/openai_soc2018_mean_summary.csv`

This analysis reads the across-month mean work-related OpenAI IWA occupation usage
file and compares usage with 2024 OEWS annual mean wages. It reports both
employment-weighted and unweighted Pearson/Spearman correlations.

## Coverage

| openai_measure | occupations | occupations_with_wage |
| --- | --- | --- |
| Work-related U.S. messages | 867 | 829 |

### IWA mapping and released-label coverage

| coverage_category | occupations | occupations_with_wage |
| --- | --- | --- |
| no_onet_iwa_links | 69 | 47 |
| no_released_iwa_links | 2 | 2 |
| released_iwa_coverage | 796 | 780 |

## Correlations

| measure | usage | n | weighted_pearson | weighted_spearman | pearson | spearman |
| --- | --- | --- | --- | --- | --- | --- |
| Work-related U.S. messages | Mean apportioned share | 829 | 0.122 | 0.195 | 0.067 | 0.252 |
| Work-related U.S. messages | Mean apportioned share per million workers | 829 | 0.276 | 0.514 | 0.129 | 0.441 |

## Outputs

- `openai_usage_wage_analysis_panel.csv`
- `openai_usage_wage_correlations.csv`
- `winsor_bounds.csv`
- `output/openai_iwa_wages/figures/mean_share_vs_wages.png`
- `output/openai_iwa_wages/figures/mean_share_per_million_workers_vs_wages.png`

## Notes

- `Mean apportioned share` is the monthly IWA-to-SOC 2018 usage share averaged
  across all available months.
- `Mean apportioned share per million workers` divides that share by imputed
  OEWS employment and multiplies by one million.
- Correlations use p1/p99 winsorized usage values within each OpenAI measure
  and usage variant.
- Weighted correlations use `oews_tot_emp_imputed` as weights.
- The full 867-occupation universe is retained. A zero with
  `zero_fill_reason=no_onet_iwa_links` means the occupation has no O*NET IWA
  mapping; `no_released_iwa_links` means it has IWA mappings but none appears
  separately in the OpenAI release. Those are coverage conventions, not
  observations of zero ChatGPT use.
