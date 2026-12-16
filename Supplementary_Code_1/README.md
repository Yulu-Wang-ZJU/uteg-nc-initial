# Supplementary Code 1

Additional analyses for Supplementary Methods A2 and A5, Figs. S2b and S10, Table S13, and Supplementary Data 1, 4 and 5. The primary analysis is archived separately in Current_analysis_code.zip and Aggregate_CSV.zip at the revision specified in Reviewer_README.txt. The present supplement extends that revision. The source code in this supplement is distributed under the same Apache License 2.0. Access to individual records is controlled.

## Check the aggregate results

Use Python 3.12 with assertions enabled. Run commands from inside this directory after extraction.

    python -B -X utf8 verify_additional.py
    python -B -X utf8 controls/test_inputs.py

The first command checks SHA-256 digests, denominators, repeat counts, mean rates, sample SDs and paired differences. It reads 15 aggregate CSVs and needs no hospital files or third-party packages. The second command tests the five-table input check in a temporary directory. Optional commands below require the primary analysis and plotting dependencies. The numerical test reads the primary ZIP and checks the SHA-256 digest of its fitting module. It tests parameter recovery, masked tails and agreement between the two EXP4 implementations using synthetic signals.

    python -B -X utf8 fit/test_fits.py ../Current_analysis_code.zip
    python -B -X utf8 plot_s2b.py aggregate/Huzhou_gate_summary.csv S2b_Huzhou.pdf

## Interpret the tables

* SA, HZ and HB denote SAHZU, Huzhou and Hubei. Arms are named source_to_target. Counts across overlapping repeats are events. A false negative (FN) is a low or high reference MA reported as normal. Its rate uses reported abnormal references. Unreported results are excluded from accuracy and remain in the reporting-rate denominator.
* Additional_gate gives the exploratory 15-minute comparison after the initial results had been examined. Each setting contains 100 repeats in each of nine directions. Only the three transfers to Huzhou change in this comparison. The primary results, including Fig. S2, retain their original rules. Thresholds and auxiliary fits use the local development data in each repeat. These cohorts have been examined before.
* Huzhou_gate retains all six checks. The original rule screens high risk and uses amplitude bounds. Q90 adds the low-risk-score check for low MA at the 90th percentile among out-of-fold normal predictions and reselects the abnormal-state rules. Q75 further restricts normal reports. LOO90, LOO95 and LowMax apply alternative margins to the Q90 rule. For LOO95 we leave one group out at a time and use the 95th percentile of the auxiliary regression errors (estimate minus reference), bounded below by zero. We issue an eligible normal result if the auxiliary estimate minus that margin exceeds 50 mm. Huzhou_gate_margins retains development summaries. Hubei_low_check provides the separate Q90 comparison at Hubei. The final Hubei rule is unchanged.
* First_report_destinations links first reports to reassessment at 15 minutes in two transfers to SAHZU. We count corrected, withheld and new FN events separately. The final denominator can differ from that at the first report.
* Files 08 to 13 cover the 15-minute EXP3 versus EXP4 comparison in Fig. S10 and Table S13. Each of 100 repeats samples 220 of 244 SAHZU test records. Both copies of fitting_core.py fit EXP3 with three coefficients and the shape exponent fixed at one. This comparison refits EXP3 and uses the stored primary EXP4 fits. Files 09 and 10 express rates as fractions. Blank ratios have zero denominators. The summaries retain the valid counts.

## Reconstruct Fig. S10 and Table S13 from the aggregate files

Run verify_additional.py to check the denominators and to recalculate the summary statistics from the repeat files. The centre-level signal summaries in file 08 require controlled signals for a full refit.

* Fig. S10a,b. In 08_fit_summary.csv use the SAHZU, Huzhou and Hubei rows. For each model (F3 or F4), use the columns ending in signal_MAE_V_median and signal_R2_median, respectively.
* Fig. S10c,d. In 13_fit_matched_rank_summary.csv select dev_n = 60. Use HZ_to_SA for single-source and HZ+HB_to_SA for dual-source transfer. Order by matched_pct from 5 to 100 in steps of five. For each model plot accuracy_pct_mean against reporting_rate_pct_mean, using its F3_ or F4_ prefix. The logistic rankings in file 10 use equal counts for the two models within each repeat.
* Table S13. In 11_fit_summary_by_arm.csv use both development sizes (60 and 54), both arms and both models. Use the mean and sample SD columns for the four readout errors and the class-specific reporting results. File 09 contains the 800 repeat rows and file 12 gives paired differences (EXP4 minus EXP3).

## Controlled reproduction

Substitute absolute paths for capitalized names. Use the study environment specified in Current_analysis_code/README.md. BASE_CODE denotes the extracted Current_analysis_code folder. TABLES contains only the five authorized tables, PROTOCOL contains training_metadata.csv and splits, and BASELINE is a separate approved version manifest. Its source_sha256 dictionary covers the five tables, training metadata and five partitions, and UTEG_q_sha256 identifies the refitted coefficient array. Keep manifests, intermediate files and individual records in the controlled environment.

    python -B -X utf8 controls/verify_inputs.py --tables TABLES --protocol PROTOCOL --baseline BASELINE

Run the primary reproduce.py command described in the primary README. WORK is its --work directory, containing data and run. Keep the runtime predictions. Use fresh output paths outside WORK. Create empty SCRATCH and FIT_RESULTS directories first. Do not create GATE_RESULTS in advance.

    python -B -X utf8 controls/verify_inputs.py --tables TABLES --protocol PROTOCOL --baseline BASELINE --prepared WORK/data
    python -B -X utf8 additional_gates.py --work WORK --out GATE_RESULTS
    python -B -X utf8 additional_gates.py --check GATE_RESULTS
    python -B -X utf8 fit/prefit.py BASE_CODE TABLES SCRATCH 0 2 WORK
    python -B -X utf8 fit/prefit.py BASE_CODE TABLES SCRATCH 1 2 WORK
    python -B -X utf8 fit/compare_representation.py SCRATCH ../Aggregate_CSV.zip WORK 0 1 BASE_CODE
    python -B -X utf8 fit/summarize_representation.py SCRATCH FIT_RESULTS WORK

The optional five-table check (controls/check_inputs.py) accepts --tables TABLES --approved DIGESTS and optionally --run-manifest WORK/data/inputs.json. DIGESTS maps each of the five base filenames to its SHA-256 digest. Use a version reference kept separately from the run.

## Measurement and fitting

At SAHZU and Huzhou, 397 available auxiliary coagulation index values correspond to −0.6516 R − 0.3772 K + 0.1224 MA + 0.0759 angle − 7.7922 (minutes, mm and degrees). We read 79 Hubei values from TEG reports. Two Huzhou values were missing. The two neural networks used observed values as auxiliary training targets. The index was not a model input.

The checks verify calculations on the supplied inputs. They do not assess prospective performance.
