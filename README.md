# U-TEG analysis code and aggregate results

[Primary analysis](02_code/README.md) uses the [38 summary tables](03_results/). [Supplementary Code 1](Supplementary_Code_1/README.md) includes 15 additional aggregate tables. Individual study records, signals and partitions are excluded.

## Verify the results

From a fresh checkout, use Python 3.12 with assertions enabled. The aggregate checks do not require study records. Keep original line endings for SHA-256 verification.

~~~sh
cd 02_code
python -B -X utf8 verify_summaries.py --results ../03_results
cd ../Supplementary_Code_1
python -B -X utf8 verify_additional.py
python -B -X utf8 controls/test_inputs.py
~~~

For a checkout pinned to the first commit on Windows, use Git with core.autocrlf=false when cloning to preserve the checksums. The current default branch already preserves line endings.

Source code is distributed under the Apache License 2.0. Access to individual study records is controlled separately.

## EXP3 and EXP4 comparison

The [primary fitting code](02_code/fitting_core.py) and [supplementary implementation](Supplementary_Code_1/fit/fitting_core.py) both fit EXP3 with the shape exponent fixed at one. The main analysis uses EXP4. For Supplementary Fig. S10 and Table S13, see the [instructions](Supplementary_Code_1/README.md) and [aggregate tables 08 to 13](Supplementary_Code_1/aggregate/). Each 15-minute comparison uses 220 of 244 SAHZU test records per repeat.
