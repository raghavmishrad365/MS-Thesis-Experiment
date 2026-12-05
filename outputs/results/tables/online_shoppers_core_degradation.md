Degradation relative to FP16; ratio only where the accuracy drop reaches the 1-point floor (online_shoppers, core)

| Model | Precision | Metric | FP16 | Level | Absolute drop (faithfulness scale) | Relative drop | Accuracy drop (points) | Ratio |
|---|---|---|---|---|---|---|---|---|
| Phi-3-Mini | INT8 | Rank agreement (tau) | 0.044 | 0.051 | -0.007 | -0.167 | 1.00 | -13.06 |
| Phi-3-Mini | INT8 | Sign agreement | 0.767 | 0.778 | -0.010 | -0.013 | 1.00 | -1.04 |
| Phi-3-Mini | INT8 | Hallucinated-driver rate | 0.701 | 0.703 | 0.001 | 0.004 | 1.00 | 0.35 |
| Phi-3-Mini | INT8 | Omitted-driver rate | 0.538 | 0.540 | 0.002 | 0.004 | 1.00 | 0.35 |
| Phi-3-Mini | INT4 | Rank agreement (tau) | 0.044 | 0.064 | -0.020 | -0.464 | 3.67 | -9.92 |
| Phi-3-Mini | INT4 | Sign agreement | 0.767 | 0.678 | 0.090 | 0.117 | 3.67 | 2.49 |
| Phi-3-Mini | INT4 | Hallucinated-driver rate | 0.701 | 0.738 | 0.037 | 0.123 | 3.67 | 2.62 |
| Phi-3-Mini | INT4 | Omitted-driver rate | 0.538 | 0.596 | 0.058 | 0.125 | 3.67 | 2.67 |
| Llama-3-8B | INT8 | Rank agreement (tau) | -0.064 | -0.068 | 0.004 | -0.063 | 2.00 | -1.20 |
| Llama-3-8B | INT8 | Sign agreement | 0.637 | 0.664 | -0.027 | -0.042 | 2.00 | -0.81 |
| Llama-3-8B | INT8 | Hallucinated-driver rate | 0.707 | 0.702 | -0.005 | -0.017 | 2.00 | -0.33 |
| Llama-3-8B | INT8 | Omitted-driver rate | 0.552 | 0.543 | -0.008 | -0.018 | 2.00 | -0.35 |
| Llama-3-8B | INT4 | Rank agreement (tau) | -0.064 | -0.024 | -0.040 | 0.627 | -5.33 | below floor |
| Llama-3-8B | INT4 | Sign agreement | 0.637 | 0.679 | -0.042 | -0.067 | -5.33 | below floor |
| Llama-3-8B | INT4 | Hallucinated-driver rate | 0.707 | 0.713 | 0.006 | 0.021 | -5.33 | below floor |
| Llama-3-8B | INT4 | Omitted-driver rate | 0.552 | 0.563 | 0.011 | 0.025 | -5.33 | below floor |
