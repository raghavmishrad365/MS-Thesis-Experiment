Per-instance changes from FP16 and the most frequent first-named driver (online_shoppers, core); shares of instances

| Model | Precision | n | Most frequent first driver | Paired n | Identical list | Same set | Hallucinated: worse | Hallucinated: better | Hallucinated: unchanged | Mean change in hallucinated drivers |
|---|---|---|---|---|---|---|---|---|---|---|
| Phi-3-Mini | FP16 | 300 | ProductRelated_Duration (0.85) |  |  |  |  |  |  |  |
| Phi-3-Mini | INT8 | 300 | ProductRelated_Duration (0.84) | 300 | 0.67 | 0.74 | 0.08 | 0.07 | 0.85 | +0.007 |
| Phi-3-Mini | INT4 | 300 | ProductRelated_Duration (0.87) | 300 | 0.23 | 0.30 | 0.28 | 0.11 | 0.62 | +0.173 |
| Llama-3-8B | FP16 | 300 | ProductRelated (0.95) |  |  |  |  |  |  |  |
| Llama-3-8B | INT8 | 300 | ProductRelated (0.95) | 300 | 0.77 | 0.83 | 0.04 | 0.06 | 0.91 | -0.020 |
| Llama-3-8B | INT4 | 300 | ProductRelated (0.97) | 300 | 0.34 | 0.49 | 0.16 | 0.15 | 0.69 | +0.013 |
