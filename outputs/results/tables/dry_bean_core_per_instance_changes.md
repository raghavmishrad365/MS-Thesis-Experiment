Per-instance changes from FP16 and the most frequent first-named driver (dry_bean, core); shares of instances

| Model | Precision | n | Most frequent first driver | Paired n | Identical list | Same set | Hallucinated: worse | Hallucinated: better | Hallucinated: unchanged | Mean change in hallucinated drivers |
|---|---|---|---|---|---|---|---|---|---|---|
| Phi-3-Mini | FP16 | 200 | ShapeFactor3 (0.93) |  |  |  |  |  |  |  |
| Phi-3-Mini | INT8 | 200 | ShapeFactor3 (0.87) | 200 | 0.54 | 0.67 | 0.11 | 0.10 | 0.80 | +0.020 |
| Phi-3-Mini | INT4 | 200 | ShapeFactor3 (1.00) | 200 | 0.04 | 0.10 | 0.40 | 0.13 | 0.47 | +0.295 |
| Llama-3-8B | FP16 | 200 | roundness (0.72) |  |  |  |  |  |  |  |
| Llama-3-8B | INT8 | 200 | roundness (0.69) | 200 | 0.56 | 0.66 | 0.04 | 0.03 | 0.94 | +0.010 |
| Llama-3-8B | INT4 | 200 | ShapeFactor4 (0.50) | 200 | 0.00 | 0.10 | 0.14 | 0.20 | 0.66 | -0.050 |
