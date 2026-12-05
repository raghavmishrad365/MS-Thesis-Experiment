Degradation ratio and alternatives, Dry Bean, core instances (paired bootstrap)

| Comparison | Metric | Relative faithfulness drop [CI] | Accuracy drop, points [CI] | Ratio | Ratio CI (defined resamples) | Share defined | Faithfulness minus accuracy relative drop [CI] | Ratio to perplexity rise [CI] |
|---|---|---|---|---|---|---|---|---|
| Phi-3-Mini FP16 to INT8 | Rank agreement | +0.040 [-0.029, +0.109] | +0.00 [+0.00, +0.00] |  |  | 0.00 | +0.040 [-0.029, +0.109] | +48.484 [-35.119, +131.1] |
| Phi-3-Mini FP16 to INT8 | Sign agreement | -0.000 [-0.052, +0.049] | +0.00 [+0.00, +0.00] |  |  | 0.00 | -0.000 [-0.052, +0.049] | -0.082 [-62.175, +59.173] |
| Phi-3-Mini FP16 to INT8 | Hallucinated-driver rate | +0.010 [-0.023, +0.042] | +0.00 [+0.00, +0.00] |  |  | 0.00 | +0.010 [-0.023, +0.042] | +11.447 [-28.216, +50.318] |
| Phi-3-Mini FP16 to INT8 | Omitted-driver rate | +0.010 [-0.023, +0.042] | +0.00 [+0.00, +0.00] |  |  | 0.00 | +0.010 [-0.023, +0.042] | +11.447 [-28.216, +50.318] |
| Phi-3-Mini FP16 to INT4 | Rank agreement | -0.087 [-0.196, +0.006] | +0.00 [+0.00, +0.00] |  |  | 0.00 | -0.087 [-0.196, +0.006] | -1.302 [-2.945, +0.095] |
| Phi-3-Mini FP16 to INT4 | Sign agreement | +0.017 [-0.056, +0.086] | +0.00 [+0.00, +0.00] |  |  | 0.00 | +0.017 [-0.056, +0.086] | +0.257 [-0.846, +1.296] |
| Phi-3-Mini FP16 to INT4 | Hallucinated-driver rate | +0.190 [+0.136, +0.244] | +0.00 [+0.00, +0.00] |  |  | 0.00 | +0.190 [+0.136, +0.244] | +2.862 [+2.044, +3.672] |
| Phi-3-Mini FP16 to INT4 | Omitted-driver rate | +0.216 [+0.160, +0.271] | +0.00 [+0.00, +0.00] |  |  | 0.00 | +0.216 [+0.160, +0.271] | +3.252 [+2.413, +4.080] |
| Llama-3-8B FP16 to INT8 | Rank agreement | +0.036 [-0.040, +0.103] | +0.00 [+0.00, +0.00] |  |  | 0.00 | +0.036 [-0.040, +0.103] | +24.711 [-27.506, +69.833] |
| Llama-3-8B FP16 to INT8 | Sign agreement | +0.032 [-0.000, +0.064] | +0.00 [+0.00, +0.00] |  |  | 0.00 | +0.032 [-0.000, +0.064] | +21.973 [-0.174, +43.319] |
| Llama-3-8B FP16 to INT8 | Hallucinated-driver rate | +0.006 [-0.017, +0.028] | +0.00 [+0.00, +0.00] |  |  | 0.00 | +0.006 [-0.017, +0.028] | +3.839 [-11.616, +18.761] |
| Llama-3-8B FP16 to INT8 | Omitted-driver rate | +0.006 [-0.017, +0.028] | +0.00 [+0.00, +0.00] |  |  | 0.00 | +0.006 [-0.017, +0.028] | +3.839 [-11.616, +18.761] |
| Llama-3-8B FP16 to INT4 | Rank agreement | +1.044 [+0.935, +1.149] | -5.50 [-13.50, +2.50] |  | [+3.115, +19.409] | 0.05 | +1.452 [+0.890, +2.446] | +71.481 [+64.002, +78.656] |
| Llama-3-8B FP16 to INT4 | Sign agreement | +0.128 [+0.070, +0.186] | -5.50 [-13.50, +2.50] |  | [+0.270, +2.469] | 0.05 | +0.535 [-0.024, +1.518] | +8.742 [+4.790, +12.760] |
| Llama-3-8B FP16 to INT4 | Hallucinated-driver rate | -0.028 [-0.078, +0.020] | -5.50 [-13.50, +2.50] |  | [-0.857, +0.174] | 0.05 | +0.379 [-0.161, +1.350] | -1.933 [-5.341, +1.377] |
| Llama-3-8B FP16 to INT4 | Omitted-driver rate | -0.028 [-0.078, +0.020] | -5.50 [-13.50, +2.50] |  | [-0.857, +0.174] | 0.05 | +0.379 [-0.161, +1.350] | -1.933 [-5.341, +1.377] |

Relative drops are on the higher-is-better scale (rates as 1 minus rate), so a positive value is a loss. The ratio is defined only where the accuracy drop reaches the one-point floor; its interval is taken over the resamples in which it is defined, and the share of such resamples is shown. Perplexity rise from the Colab anchor (one value per build, so its own uncertainty is not included).
