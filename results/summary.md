# Results summary

## All main models

| run | params | val_macroF1 | test_macroF1 | test_acc | test_top5 | latency_ms | size_mb |
|---|---|---|---|---|---|---|---|
| baseline_relu_ce | 1,177,319 | 0.6263 | 0.6214 | 0.6358 | 0.9804 | 2.2282 | 23.7 |
| augmented_relu_ce | 1,177,319 | 0.6017 | 0.6121 | 0.6509 | 0.9889 | 2.2977 | 23.7 |
| custom_swish_ce_resse | 1,188,713 | 0.6154 | 0.6172 | 0.6521 | 0.9894 | 3.9933 | 24.0 |
| transfer_frozen | 2,266,951 | 0.3717 | 0.3737 | 0.4603 | 0.9583 | 7.2364 | 9.8146 |
| transfer_finetune | 2,266,951 | 0.5096 | 0.5093 | 0.5861 | 0.9827 | 7.9400 | 34.0 |

## Activation ablation

| activation | run | params | val_macroF1 | test_macroF1 | test_acc | test_top5 | latency_ms | size_mb |
|---|---|---|---|---|---|---|---|---|
| relu | abl_relu_ce_resse | 1,188,713 | 0.6148 | 0.6272 | 0.6573 | 0.9882 | 3.2067 | 24.0 |
| swish | custom_swish_ce_resse | 1,188,713 | 0.6154 | 0.6172 | 0.6521 | 0.9894 | 3.9933 | 24.0 |
| hardswish | abl_hardswish_ce_resse | 1,188,713 | 0.6048 | 0.6224 | 0.6571 | 0.9884 | 3.5882 | 24.0 |

## Loss ablation

| loss | run | params | val_macroF1 | test_macroF1 | test_acc | test_top5 | latency_ms | size_mb |
|---|---|---|---|---|---|---|---|---|
| ce | custom_swish_ce_resse | 1,188,713 | 0.6154 | 0.6172 | 0.6521 | 0.9894 | 3.9933 | 24.0 |
| ls | abl_swish_ls_resse | 1,188,713 | 0.6076 | 0.6220 | 0.6609 | 0.9872 | 2.9547 | 24.0 |
| focal | abl_swish_focal_resse | 1,188,713 | 0.6041 | 0.5998 | 0.6395 | 0.9887 | 3.2253 | 24.0 |

## Layer ablation

| residual_se | run | params | val_macroF1 | test_macroF1 | test_acc | test_top5 | latency_ms | size_mb |
|---|---|---|---|---|---|---|---|---|
| False | abl_swish_ce_plain | 1,177,319 | 0.6223 | 0.6001 | 0.6438 | 0.9883 | 2.1719 | 23.7 |
| True | custom_swish_ce_resse | 1,188,713 | 0.6154 | 0.6172 | 0.6521 | 0.9894 | 3.9933 | 24.0 |

## Per-class metrics (best model, test)

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| angry | 0.5558 | 0.5616 | 0.5587 | 958 |
| disgust | 0.7600 | 0.5135 | 0.6129 | 111 |
| fear | 0.4897 | 0.4648 | 0.4770 | 1,024 |
| happy | 0.8287 | 0.8292 | 0.8290 | 1,774 |
| neutral | 0.5720 | 0.5831 | 0.5775 | 1,233 |
| sad | 0.5019 | 0.5196 | 0.5106 | 1,247 |
| surprise | 0.7798 | 0.7882 | 0.7840 | 831 |

## Most frequent confusions (best model, test)

| count | true | predicted |
|---|---|---|
| 215 | sad | neutral |
| 209 | neutral | sad |
| 191 | fear | sad |
| 167 | sad | fear |
| 149 | angry | sad |

## Recommendation

- Best by validation macro-F1: **baseline_relu_ce** (val 0.6263, test 0.6214, 2.23 ms, 23.7 MB)
- Fastest within 0.01 val macro-F1 of the best (on-device pick): **abl_swish_ce_plain** (val 0.6223, test 0.6001, 2.17 ms, 23.7 MB)
