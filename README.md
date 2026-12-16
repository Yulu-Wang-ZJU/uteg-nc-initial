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

## EXP3 comparator

For the additional 15-minute EXP3 versus EXP4 comparison, use [the supplementary fitting implementation](Supplementary_Code_1/fit/fitting_core.py) and its [instructions](Supplementary_Code_1/README.md). The legacy optional F3 path in 02_code/fitting_core.py passes three parameters to a four-parameter function and cannot reproduce this comparison.
