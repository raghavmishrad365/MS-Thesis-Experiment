Correctly identified drivers per condition, 5 percent threshold

| Dataset | Model | Precision | Named | Genuine | Identified | Relative drop, 1 minus hallucinated rate | Relative drop, 1 minus omitted rate |
|---|---|---|---|---|---|---|---|
| Online Shoppers | Phi-3-Mini | FP16 | 1500 | 970 | 448 |  |  |
| Online Shoppers | Phi-3-Mini | INT8 | 1500 | 970 | 446 | +0.004 | +0.004 |
| Online Shoppers | Phi-3-Mini | INT4 | 1496 | 970 | 392 | +0.123 | +0.125 |
| Online Shoppers | Llama-3-8B | FP16 | 1483 | 970 | 435 |  |  |
| Online Shoppers | Llama-3-8B | INT8 | 1485 | 970 | 443 | -0.017 | -0.018 |
| Online Shoppers | Llama-3-8B | INT4 | 1476 | 970 | 424 | +0.021 | +0.025 |
| Dry Bean | Phi-3-Mini | FP16 | 1000 | 1264 | 421 |  |  |
| Dry Bean | Phi-3-Mini | INT8 | 1000 | 1264 | 417 | +0.010 | +0.010 |
| Dry Bean | Phi-3-Mini | INT4 | 968 | 1264 | 330 | +0.190 | +0.216 |
| Dry Bean | Llama-3-8B | FP16 | 1000 | 1264 | 354 |  |  |
| Dry Bean | Llama-3-8B | INT8 | 1000 | 1264 | 352 | +0.006 | +0.006 |
| Dry Bean | Llama-3-8B | INT4 | 1000 | 1264 | 364 | -0.028 | -0.028 |
