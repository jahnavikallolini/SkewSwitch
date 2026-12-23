# Eval digest

rows: 12960; cases: 18; GPU: Tesla T4; threads: [np.int64(2)]

## Oracle gap (mean/median over eval batches)
| strategy   |      mean |   median |     max |   count |
|:-----------|----------:|---------:|--------:|--------:|
| block      | 2.13683   | 1.53946  | 8.09811 |     720 |
| fixed_thr  | 1.62257   | 1.11297  | 7.56961 |     720 |
| hybrid     | 1.74221   | 1.32823  | 8.55244 |     720 |
| model      | 0.517352  | 0.481801 | 4.0882  |     720 |
| rule       | 0.46363   | 0.417459 | 2.96688 |     720 |
| thread     | 0.0109081 | 0        | 2.24077 |     720 |
| warp       | 1.03896   | 0.875505 | 4.06047 |     720 |

## Selection accuracy
| strategy   |   accuracy |   n |   median_selector_ms |
|:-----------|-----------:|----:|---------------------:|
| fixed_thr  |  0.0958333 | 720 |              1.11235 |
| model      |  0.929167  | 720 |              1.10145 |
| rule       |  0.983333  | 720 |              1.09915 |

## Cost-model error on eval
| kernel   |   n |     MAPE |   median_abs_log_error |
|:---------|----:|---------:|-----------------------:|
| thread   | 720 | 0.432809 |               0.116323 |
| warp     | 720 | 0.478419 |               0.106495 |
| block    | 720 | 0.196942 |               0.107102 |
