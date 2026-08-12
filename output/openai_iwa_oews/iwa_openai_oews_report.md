# OpenAI IWA to OEWS Employment Apportionment

Generated 2026-08-12.

## Sources

- OpenAI Signals CSVs in `input/oai_260616/data-download-csv`. The bundled README defines `share_of_messages` as a differentially private weighted share in `[0, 1]`; the two O*NET IWA files are monthly U.S. IWA shares, one among all U.S. messages and one among work-related U.S. messages.
- O*NET 30.2 files in `input/db_30_2_excel`. The O*NET 30.2 dictionary documents `IWA Reference`, `DWA Reference`, and `Tasks to DWAs`; it also states that the current O*NET-SOC 2019 taxonomy is based on the transition to the 2018 SOC.
- OEWS May 2024 national data in `output/oews/national_M2024_dl.csv`.

## Method

1. Collapse the existing O*NET 30.2 task-DWA-IWA detail mapping to one row per `iwa_id` x six-digit `soc_2018`. This avoids duplicating OEWS employment across multiple O*NET-SOC suboccupations under the same SOC code.
2. Merge OEWS to SOC 2018 using exact SOC matches plus the repo's simple trailing-zero broad-code fallback. Exact detailed SOC matches are used first. When OEWS only reports a broader detailed-family code ending in `0`, employment is divided equally across matching SOC 2018 detailed occupations in the repo's SOC universe. Other OEWS aggregate reporting codes are not allocated through the SOC 2010 to SOC 2018 crosswalk or `group_id`; for example, `25-2052` is not split across `25-2055` and `25-2056` in this pipeline.
3. Impute missing linked SOC 2018 employment to the median employment among unique linked SOC 2018 occupations with OEWS employment. This avoids letting occupations with more IWA links receive extra weight in the imputation statistic.
4. Within each IWA, compute `employment_weight_within_iwa = oews_tot_emp_imputed / sum(oews_tot_emp_imputed)`.
5. For each OpenAI measure/month/IWA, allocate only by employment: `soc_2018_apportioned_share_of_messages = openai_iwa_share_of_messages * employment_weight_within_iwa`.
6. Average the monthly SOC 2018 apportioned shares across all available months to produce the mean summary.

No alternate exposure outputs are implemented. The link count columns remain in the static link and panel outputs as diagnostics for later methodological changes.

## Outputs

| artifact | rows | description |
| --- | --- | --- |
| iwa_soc2018_employment_links.csv | 14,171 | Static IWA x SOC 2018 link table with OEWS employment and employment weights. |
| openai_iwa_month.csv | 6,930 | Stacked OpenAI IWA month data with mapping and employment coverage fields. |
| openai_iwa_soc2018_month_panel.csv | 325,710 | IWA x SOC 2018 x month panel with employment-apportioned OpenAI shares. |
| openai_soc2018_month_summary.csv | 36,414 | SOC 2018 x month summary, summing apportioned shares across IWAs. |
| openai_soc2018_mean_summary.csv | 867 | SOC 2018 summary with separate mean usage columns for each OpenAI IWA measure. |
| openai_iwa_unmatched.csv | 42 | OpenAI IWA rows that cannot be mapped to O*NET 30.2, currently the privacy bucket `Other IWA`. |
| openai_iwa_oews_month_checks.csv | 42 | Month-level allocation checks. |
| openai_iwa_oews_weight_checks.csv | 6,888 | IWA-level checks that employment weights sum to one and allocated shares recover source IWA shares. |

## Coverage

| metric | value |
| --- | --- |
| IWA-SOC links | 14,171 |
| IWAs in O*NET 30.2 mapping | 332 |
| SOC 2018 occupations in links | 798 |
| Links with direct/broad OEWS employment | 13,939 |
| Links imputed to median employment | 232 |
| Median employment used for imputation | 43,105 |
| OpenAI rows | 6,930 |
| Apportioned link-month rows | 325,710 |
| SOC 2018 month summary rows | 36,414 |
| SOC 2018 mean summary rows | 867 |

### OpenAI Measures

| openai measure | months | iwa labels | mapped iwa labels | unmatched iwa labels | rows |
| --- | --- | --- | --- | --- | --- |
| us_all_messages_iwa_share | 21 | 165 | 164 | 1 | 3,465 |
| us_work_related_messages_iwa_share | 21 | 165 | 164 | 1 | 3,465 |

### Month Checks

| openai measure | months | source share min | source share max | unmatched share mean | max abs allocation residual |
| --- | --- | --- | --- | --- | --- |
| us_all_messages_iwa_share | 21 | 1.0000 | 1.0001 | 0.0174 | 0.0000 |
| us_work_related_messages_iwa_share | 21 | 0.9999 | 1.0001 | 0.0158 | 0.0000 |

### Apportionment Sensitivity Diagnostic

The exposure outputs use employment apportionment only. As a diagnostic, the table
below compares the resulting occupation-level mean shares with equal allocation
and three link-count-based ways of distributing IWA shares across linked
occupations. These diagnostic allocations are not saved as exposure outputs. The
Spearman correlations suggest that rank order is fairly stable, while the lower
Pearson correlations and maximum absolute differences show that the level of the
occupation exposure measure is meaningfully sensitive to the apportionment
assumption.

| openai measure | diagnostic apportionment | n occupations | pearson vs employment | spearman vs employment | mean abs difference | max abs difference |
| --- | --- | --- | --- | --- | --- | --- |
| us_all_messages_iwa_share | equal | 867 | 0.4496 | 0.8257 | 0.0012 | 0.0448 |
| us_all_messages_iwa_share | link_dwa_count | 867 | 0.4764 | 0.8242 | 0.0011 | 0.0439 |
| us_all_messages_iwa_share | link_task_count | 867 | 0.4477 | 0.8220 | 0.0011 | 0.0435 |
| us_all_messages_iwa_share | link_task_dwa_link_count | 867 | 0.4573 | 0.8225 | 0.0011 | 0.0436 |
| us_work_related_messages_iwa_share | equal | 867 | 0.5033 | 0.8353 | 0.0011 | 0.0554 |
| us_work_related_messages_iwa_share | link_dwa_count | 867 | 0.5356 | 0.8340 | 0.0011 | 0.0506 |
| us_work_related_messages_iwa_share | link_task_count | 867 | 0.4665 | 0.8311 | 0.0011 | 0.0590 |
| us_work_related_messages_iwa_share | link_task_dwa_link_count | 867 | 0.4952 | 0.8306 | 0.0011 | 0.0553 |

### Zero Usage In Mean Summary

| usage column | zero occupation count | nonzero occupation count |
| --- | --- | --- |
| mean_us_all_messages_iwa_share | 71 | 796 |
| mean_us_work_related_messages_iwa_share | 71 | 796 |

### Mean Summary Window

| months | first month | last month |
| --- | --- | --- |
| 21 | 2024-07-01 | 2026-03-01 |

### Unmatched OpenAI Labels

| openai measure | iwa id | months | mean share | max share |
| --- | --- | --- | --- | --- |
| us_all_messages_iwa_share | Other IWA | 21 | 0.0174 | 0.0253 |
| us_work_related_messages_iwa_share | Other IWA | 21 | 0.0158 | 0.0213 |

## Outstanding Questions

- The OpenAI release groups rare IWA labels under `Other IWA`; this bucket is intentionally left unallocated because it does not correspond to a specific O*NET IWA.
- OEWS is SOC 2018 while O*NET 30.2 is O*NET-SOC 2019. This script allocates at six-digit SOC 2018 and keeps the contributing O*NET-SOC suboccupation codes as diagnostics.
- The occupation-level exposure measure is sensitive to how IWA-level OpenAI shares are apportioned across occupations linked to the same IWA. Employment apportionment is the active choice here, but sensitivity to this choice should be kept in mind when interpreting levels or wage correlations.
- Median employment imputation now uses unique linked SOC 2018 occupations rather than link-expanded IWA-SOC rows. The imputed SOCs should still be reviewed if these outputs become inputs to a production apportionment.
- The OEWS merge intentionally does not use the SOC 2010 to SOC 2018 crosswalk or `group_id` to allocate non-trailing-zero aggregate reporting codes. Known cases such as `25-2052` are left unmatched to SOC 2018 children and handled by the median-imputation rule above.
- The OpenAI shares are differentially private rounded shares, so monthly source totals can be close to, but not exactly, 1.
