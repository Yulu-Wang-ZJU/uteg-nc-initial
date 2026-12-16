# Supplementary Code 1

Additional analyses for Supplementary Methods A2 and A5, Fig. S2b, and Supplementary Data 1, 4 and 5. The primary analysis is archived separately in Current_analysis_code.zip and Aggregate_CSV.zip at the revision specified in Reviewer_README.txt. The present supplement extends that revision. The source code in this supplement is distributed under the same Apache License 2.0. Access to individual records is controlled.

## Check the aggregate results

Use Python 3.12 with assertions enabled. Run commands from inside this directory after extraction.

    python -B -X utf8 verify_additional.py
    python -B -X utf8 controls/test_inputs.py

The first command checks SHA-256 digests, denominators, repeat counts, mean rates, sample SDs and paired differences. It reads 15 aggregate CSVs and needs no hospital files or third-party packages. The second command tests the five-table input check in a temporary directory. Optional commands below require the primary analysis and plotting dependencies. Use the original ZIP as supplied for the fit test.

    python -B -X utf8 fit/test_fits.py ../Current_analysis_code.zip
    python -B -X utf8 plot_s2b.py aggregate/Huzhou_gate_summary.csv S2b_Huzhou.pdf

## Interpret the tables

* SA, HZ and HB denote SAHZU, Huzhou and Hubei. Arms are named source_to_target. Counts across overlapping repeats are events. A false negative (FN) is a low or high reference MA reported as normal. Its rate uses reported abnormal references. Unreported results are excluded from accuracy and remain in the reporting-rate denominator.
* Additional_gate gives the exploratory 15-minute comparison after the initial results had been examined. Each setting contains 100 repeats in each of nine directions. Only the three transfers to Huzhou change in this comparison. The primary results, including Fig. S2, retain their original rules. Thresholds and auxiliary fits use the local development data in each repeat. These cohorts have been examined before.
* Huzhou_gate retains all six checks. The original rule screens high risk and uses amplitude bounds. Q90 adds the low-risk-score check for low MA at the 90th percentile among out-of-fold normal predictions and reselects the abnormal-state rules. Q75 further restricts normal reports. LOO90, LOO95 and LowMax apply alternative margins to the Q90 rule. For LOO95 we leave one group out at a time and use the 95th percentile of the auxiliary regression errors (estimate minus reference), bounded below by zero. We issue an eligible normal result if the auxiliary estimate minus that margin exceeds 50 mm. Huzhou_gate_margins retains development summaries. Hubei_low_check provides the separate Q90 comparison at Hubei. The final Hubei rule is unchanged.
* First_report_destinations links first reports to reassessment at 15 minutes in two transfers to SAHZU. We count corrected, withheld and new FN events separately. The final denominator can differ from that at the first report.
* Files 08 to 13 cover the additional 15-minute EXP3 versus EXP4 comparison with 220 test records sampled from 244 per repeat. Use fit/fitting_core.py for EXP3. It fits three coefficients with the exponent fixed at one and corrects the optional three-parameter branch of the original code. The primary fits used EXP4. The repeat-level rates in files 09 and 10 are fractions. Blank ratios have zero denominators. The summaries retain the valid counts. The earlier 181-record repeats and the 201-record fixed-cohort comparisons in Supplementary Data 5 are separate.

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
