Degradation relative to FP16; ratio only where the accuracy drop reaches the 1-point floor (dry_bean, core)

| Model | Precision | Metric | FP16 | Level | Absolute drop (faithfulness scale) | Relative drop | Accuracy drop (points) | Ratio |
|---|---|---|---|---|---|---|---|---|
| Phi-3-Mini | INT8 | Rank agreement (tau) | -0.497 | -0.477 | -0.020 | 0.040 | 0.00 | below floor |
| Phi-3-Mini | INT8 | Sign agreement | 0.755 | 0.755 | -0.000 | -0.000 | 0.00 | below floor |
| Phi-3-Mini | INT8 | Hallucinated-driver rate | 0.579 | 0.583 | 0.004 | 0.010 | 0.00 | below floor |
| Phi-3-Mini | INT8 | Omitted-driver rate | 0.667 | 0.670 | 0.003 | 0.010 | 0.00 | below floor |
| Phi-3-Mini | INT4 | Rank agreement (tau) | -0.497 | -0.540 | 0.043 | -0.087 | 0.00 | below floor |
| Phi-3-Mini | INT4 | Sign agreement | 0.755 | 0.742 | 0.013 | 0.017 | 0.00 | below floor |
| Phi-3-Mini | INT4 | Hallucinated-driver rate | 0.579 | 0.659 | 0.080 | 0.190 | 0.00 | below floor |
| Phi-3-Mini | INT4 | Omitted-driver rate | 0.667 | 0.739 | 0.072 | 0.216 | 0.00 | below floor |
| Llama-3-8B | INT8 | Rank agreement (tau) | 0.495 | 0.477 | 0.018 | 0.036 | 0.00 | below floor |
| Llama-3-8B | INT8 | Sign agreement | 0.822 | 0.795 | 0.027 | 0.032 | 0.00 | below floor |
| Llama-3-8B | INT8 | Hallucinated-driver rate | 0.646 | 0.648 | 0.002 | 0.006 | 0.00 | below floor |
| Llama-3-8B | INT8 | Omitted-driver rate | 0.720 | 0.722 | 0.002 | 0.006 | 0.00 | below floor |
| Llama-3-8B | INT4 | Rank agreement (tau) | 0.495 | -0.022 | 0.517 | 1.044 | -5.50 | below floor |
| Llama-3-8B | INT4 | Sign agreement | 0.822 | 0.717 | 0.105 | 0.128 | -5.50 | below floor |
| Llama-3-8B | INT4 | Hallucinated-driver rate | 0.646 | 0.636 | -0.010 | -0.028 | -5.50 | below floor |
| Llama-3-8B | INT4 | Omitted-driver rate | 0.720 | 0.712 | -0.008 | -0.028 | -5.50 | below floor |
