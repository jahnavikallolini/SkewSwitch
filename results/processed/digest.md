# Eval digest

rows: 12960; cases: 18; GPU: Tesla T4; threads: [np.int64(2)]

## Oracle gap (mean/median over eval batches)
| strategy   |       mean |   median |      max |   count |
|:-----------|-----------:|---------:|---------:|--------:|
| block      | 2.18037    | 1.58878  | 8.09173  |     720 |
| fixed_thr  | 1.61695    | 1.11788  | 8.02311  |     720 |
| hybrid     | 1.78267    | 1.47795  | 7.14337  |     720 |
| model      | 0.545723   | 0.563137 | 3.37387  |     720 |
| rule       | 0.502253   | 0.457239 | 2.93907  |     720 |
| thread     | 0.00446759 | 0        | 0.796787 |     720 |
| warp       | 1.074      | 1.22718  | 4.00873  |     720 |

## Selection accuracy
| strategy   |   accuracy |   n |   median_selector_ms |
|:-----------|-----------:|----:|---------------------:|
| fixed_thr  |   0.109722 | 720 |              1.07475 |
| model      |   0.918056 | 720 |              1.08925 |
| rule       |   0.983333 | 720 |              1.0866  |

## Cost-model error on eval
| kernel   |   n |     MAPE |   median_abs_log_error |
|:---------|----:|---------:|-----------------------:|
| thread   | 720 | 0.44435  |               0.114388 |
| warp     | 720 | 0.526419 |               0.108397 |
| block    | 720 | 0.20367  |               0.107934 |
