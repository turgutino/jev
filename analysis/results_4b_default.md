# 4B bf16, jevforge default prompt, <=20 options (computed from per-item files)

Paper 4B: original 81.4 / ECE .057 / yes 36 / Banking77 69.0; Intent-100 77.5 / .092 / 55 / 74.6; Intent-1ep 74.9 / .134 / 49 / 76.7; Reason-9k 81.4 / .067 / 44 / 75.9.

## JevBench-231

| run | acc | ECE10 | harness acc | harness ECE | predicted yes (of 74; gold 35) | mean P(yes) | conf on wrong | wrong with conf>=.9 | predicted catch-all | mean catch-all mass |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.7879 | 0.0433 | 0.7879 | 0.0433 | 41 | 0.499 | 0.594 | 4.1% | 6 | 0.259 |
| i100 | 0.7749 | 0.0607 | 0.7749 | 0.0607 | 42 | 0.534 | 0.619 | 11.5% | 5 | 0.215 |
| i300 | 0.7706 | 0.0674 | 0.7706 | 0.0674 | 45 | 0.570 | 0.651 | 13.2% | 6 | 0.232 |
| i100_s2 | 0.7792 | 0.0688 | 0.7792 | 0.0688 | 41 | 0.512 | 0.632 | 9.8% | 4 | 0.202 |

## Paired tests on JevBench vs the same-prompt baseline (95% bootstrap CI, 4000 resamples)

| run | won / lost | sign test p | acc diff [CI] | ECE diff [CI] | ECE verdict |
|---|---|---|---|---|---|
| i100 | 3 / 6 | 0.508 | -0.013 [-0.039, +0.013] | +0.017 [-0.035, +0.050] | CI contains 0 |
| i300 | 4 / 8 | 0.388 | -0.017 [-0.048, +0.013] | +0.024 [-0.026, +0.063] | CI contains 0 |
| i100_s2 | 5 / 7 | 0.774 | -0.009 [-0.039, +0.022] | +0.025 [-0.026, +0.056] | CI contains 0 |

## Paired tests between tuned runs (JevBench)

| A -> B | won / lost | sign test p | acc diff [CI] | ECE diff [CI] | ECE verdict |
|---|---|---|---|---|---|
| i100 -> i100_s2 | 6 / 5 | 1.000 | +0.004 [-0.022, +0.030] | +0.008 [-0.028, +0.042] | CI contains 0 |
| i100 -> i300 | 6 / 7 | 1.000 | -0.004 [-0.035, +0.026] | +0.007 [-0.027, +0.044] | CI contains 0 |

## Banking77 (1000 questions)

| run | acc | ECE10 | mean confidence | wrong with conf>=.9 | won / lost | sign p | acc diff [CI] | ECE diff [CI] |
|---|---|---|---|---|---|---|---|---|
| base | 0.7030 | 0.0685 | 0.771 | 12.1% | | | | | |
| i100 | 0.7300 | 0.1121 | 0.842 | 22.6% | 54 / 27 | 0.0036 | +0.027 [+0.009, +0.044] | +0.044 [+0.028, +0.062] |
| i300 | 0.7290 | 0.1436 | 0.873 | 32.8% | 57 / 31 | 0.0073 | +0.026 [+0.009, +0.045] | +0.075 [+0.056, +0.092] |
| i100_s2 | 0.7270 | 0.1080 | 0.835 | 19.4% | 50 / 26 | 0.0079 | +0.024 [+0.007, +0.041] | +0.039 [+0.021, +0.054] |