# U-TEG analysis code and aggregate results

This package contains the computational workflow for the **14 December 2026 reanalysis** of 478 paired records. The retrospective analysis uses rounded, processed U-TEG signals. We did not evaluate real-time performance prospectively. The aggregate results are in the sibling directory `03_results/`. De-identified records, training metadata and splits are restricted to controlled access under the participating institutions’ permissions.

The archive contains source code and documentation only. Reviewers with the separate summary CSVs can check the calculations below without access to individual records. Refitting the models requires the controlled study inputs listed later.

## Check the summary tables

Run commands from this directory using Python 3.12 with assertions enabled. Replace the example directories with the corresponding local locations. The summary check uses only the Python standard library and reads the CSVs without changing them.

```sh
python -B -X utf8 verify_summaries.py --results ../03_results
```

Place the following exported CSVs together under their original names.

- `Table1_repeats.csv`, `Table1_mapping.csv`, `Table1_mapping_sampled54.csv`
- `Table2_repeats.csv`, `Table2_reporting.csv`, `Table2_reporting_sampled54.csv`
- `Supplement_fixed244.csv`, `Fig2F_confusion.csv`
- `Fig3AB_curves.csv`, `Fig3CD_working_points.csv`
- `Supplement_HGB_capability.csv`, `Fig4_matched_comparisons.csv`, `Fig1E_inset.csv`

The script recalculates means and sample SDs from 4,800 mapping rows and 2,000 reporting rows. It checks both development settings, including how the denominators determine the reported rates. It also checks Figure 2F against the fixed-cohort summary, the quota grid and full-report endpoints in Figure 3A,B, and the working points in Figure 3C,D. It compares the 36 Figure 4 values and their valid-repeat counts with the dual-source HGB summary and verifies the six values selected for Figure 1e. A failed check terminates the script. Summary comparisons cannot establish that the underlying models, splits or observations were correct.

## Refit with controlled inputs

Use a private analysis environment. The five signal and reference tables, the training metadata and all five protocol files are excluded. Use the controlled copy with random record keys. Keep the supplied row order, grouping and partitions. For a tie, use the original protocol row order, which is independent of the replacement keys. The five tables alone are insufficient.

| Required location | Contents |
| --- | --- |
| `tables/U-TEG_浙二_第二版处理曲线_舍入值.csv` | Processed SAHZU signals, six decimal places |
| `tables/U-TEG_湖州_第二版处理曲线_舍入值.csv` | Processed Huzhou signals, six significant digits |
| `tables/U-TEG_湖北_第二版处理曲线_舍入值.csv` | Processed Hubei signals, six decimal places |
| `tables/TEG_逐点曲线_399条.csv` | Reference TEG traces at five-second intervals for 399 records |
| `tables/TEG_导出参数_79条.csv` | Exported reference R, K, MA and angle for 79 records |
| `protocol/training_metadata.csv` | Fields `record`, `center`, `split_group` and `auxiliary_CI` in the original row order |
| `protocol/splits/ROLE_FREEZE.json`, `FROZEN_SPLITS.json`, `SOURCE_PLAN.json` | Centre roles, folds and source assignments in the same splits folder |
| `protocol/splits/SAHZU.json`, `external.json` | The saved repeated partitions for the target and cross-centre analyses |

The U-TEG tables contain a linkage key, sample position, retained or padded point flag, and amplitude. The reference trace table contains a linkage key, point number, time in seconds and exported value. The reader halves the exported trace value before deriving the reference readouts. The training metadata contain 460 groups and 476 finite coagulation index (CI) values. Finite CI values enter the auxiliary neural-network losses. CI is absent from the U-TEG predictors. Do not replace the stored partitions or impute missing CI values.

Use a fresh Python 3.12 environment with the versions in `requirements.txt`. The first command after installation checks file presence only. The full run verifies input hashes during processing, checks the partitions and evaluates all 100 saved repeats.

```sh
python -m pip install -r requirements.txt
python -B -X utf8 private_inputs.py --inputs ../tables --protocol ../protocol
python -B -X utf8 reproduce.py --inputs ../tables --protocol ../protocol --work ../private_work --results ../private_results --workers 6 --model-workers 1
```

Choose two new and separate output directories outside the input and code directories. Use `--workers 1 --model-workers 1` for serial model fitting. Numerical libraries and hardware can affect the last digits. Keep both output directories private. They contain fitted models, partition files, waveforms, linkage keys, individual predictions and diagnostic files. The runs write no files to the input directories.

For a one-repeat test, use the following lower-level commands with new private destinations. This still fits all input curves and checks the complete partition plan. It evaluates repeat zero and leaves across-repeat SDs undefined. Use a fresh pair of output directories for the full run.

```sh
python -B -X utf8 build_inputs.py --inputs ../tables --protocol ../protocol --out ../prepared_test --workers 4
python -B -X utf8 run.py --data ../prepared_test --work ../test_work --results ../test_results --smoke --workers 1
```

## What the programs do

- `build_inputs.py`, `fitting_core.py` and `teg_features.py` rebuild the fitted parameters for 5, 10 and 15 minutes before the analysis reads reference TEG. The earlier windows use retained prefix samples and window-specific normalization. The 15-minute fits follow each centre's processing rules.
- `run.py` stages the engine in the work directory. The engine fits the mapping models, local corrections and reporting rules. It also evaluates the fixed 244-record cohort, nine transfer configurations, the separate 301-record internal analysis, development budgets, control models and timing comparisons. The directories named `outputs` inside `engine` hold imported source modules. Keep their layout intact.
- `export_results.py` produces the main and supplementary CSVs. `check_events.py` verifies the Table 2 counts against 88,000 predictions and 440,000 release decisions across two development settings and two source configurations. It writes a private event-level file. The full driver also runs `verify_summaries.py` and writes a checksum manifest.

The primary SAHZU analysis uses 60 development records and samples 220 of 244 test records in each repeat. The sensitivity analysis uses 54 development records. The single source is Huzhou and the dual source combines Huzhou with Hubei. The fixed-cohort evaluation counts each of the 244 test records once. The Class-specific reporting gate checks both low and high MA risk for predicted normal states in the main SAHZU analysis. For Huzhou, Hubei and the repeated 301-record internal evaluation it checks high MA risk without that additional low MA check. The risk_checks column identifies these variants in Supplement_nine_reporting.csv and Supplement_internal301.csv. Repeated evaluations overlap. Pooled events cannot be interpreted as distinct individuals.

Accuracy uses released reports. Reporting rate uses the whole test subset. FNR and FPR use released abnormal and released normal references, respectively. Undefined ratios are excluded from the corresponding mean and sample SD. Columns containing `pct` are percentages. Repeat-level rate columns without that suffix use fractions. The HGB comparisons at matched observed accuracy use reference labels retrospectively.

### Reporting comparisons

The results directory includes 30 core CSVs, five reporting and cohort summaries, two endpoint comparisons and one timing file. To recreate the four reporting summaries, use the supplementary workbook and the core CSVs. The optional cohort cross-tabulation additionally requires the controlled split directory and training metadata.

    python -B -X utf8 abnormal_reporting.py --results ../03_results --data4 ../Supplementary_Data_4.xlsx --out ../reporting_summaries

Add --protocol ../protocol for the cohort counts. The S19 totals are sums over overlapping repeats. The mean FNR is the mean of repeat-level rates. The correct-report percentages count an exact low or high match among all abnormal records, including those withheld. In Supplement_abnormal_reports.csv, PPV_pooled_pct is the percentage of pooled low or high reports with an abnormal reference, regardless of direction. In Supplementary Data 4, we leave pre-gate class counts and retention rates blank when cumulative reports combine decisions from different checkpoints. Figure 4 uses rank-selected counts at fixed reporting rates and retrospective interpolation at matched accuracy. The FNR denominator must be positive, and can be fractional after interpolation.

### Endpoint constraint and gate timing

After the controlled-access run, use a new private work directory and a separate output directory.

```sh
python -B -X utf8 endpoint_ablation.py --data ../private_work/data --reference ../03_results --work ../endpoint_work --out ../endpoint_results --workers 6
```

The two variants use the same 100 SAHZU splits (60 development records, 220 test records) at 15 minutes. We removed the endpoint constraint in every fit, including development folds, and repeated the same rule selection on development data. We kept the nonnegative MA limit. Each run checks the original model against Table2_repeats.csv and Supplement_reporting_by_time.csv. In Endpoint_ablation_repeats.csv and Endpoint_ablation_summary.csv, MAE and R² use all test records. Metrics prefixed with pre_ precede report selection. Other classification metrics use the Class-specific reporting gate. Counts ending in _events sum over overlapping repeats. The three changed counts compare paired predictions (>10⁻⁹ mm), states and release decisions. Each count is shown on both variant rows.

Current_gate_timing.csv contains five single-worker runs of the first dual-source split after one warm-up. We timed fitting and scoring, rule selection, and gate application separately. Application times are means of 1,000 calls per run for 220 records with predictions and scores already computed. Repeating this command produces hardware- and load-dependent times.

## Optional figures

Install the additional plotting dependencies. Each command requires a new output directory. Times New Roman and Arial reproduce the manuscript typography. The scripts use DejaVu fonts if necessary.

```sh
python -m pip install -r requirements-figures.txt
python -B -X utf8 plots/figures1e_4.py --results ../03_results --out ../timing_plots
python -B -X utf8 plots/figure3.py --results ../03_results --out ../reporting_plots
python -B -X utf8 plots/supplement.py --results ../03_results --out ../supplement_plots
```

The timing script draws Figure 4 and the two data insets of Figure 1e separately. It omits the workflow artwork. Figure 3 displays reporting rates from 45% upward and limits its accuracy shading to 0–100%. The supplementary script draws S2, the three pages of S3, S4, S9 and S12. S8 uses the same budget plot as S12. It additionally needs `Abstract_nine_configurations.csv`, `Supplement_nine_reporting.csv`, `Supplement_nine_controls.csv`, `Supplement_nine_mapping.csv` and `Supplement_budgets.csv`.

The following command requires the **private, full-run results**. It reads individual prediction arrays, ten signal examples and fit diagnostics, checks them against the aggregate metrics and draws Figure 2. Keep the output within the controlled environment.

```sh
python -B -X utf8 plots/figure2.py --results ../private_results --out ../private_mapping_plot
```
