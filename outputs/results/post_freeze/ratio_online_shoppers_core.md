Degradation ratio and alternatives, Online Shoppers, core instances (paired bootstrap)

| Comparison | Metric | Relative faithfulness drop [CI] | Accuracy drop, points [CI] | Ratio | Ratio CI (defined resamples) | Share defined | Faithfulness minus accuracy relative drop [CI] | Ratio to perplexity rise [CI] |
|---|---|---|---|---|---|---|---|---|
| Phi-3-Mini FP16 to INT8 | Rank agreement | -0.167 [-2.154, +0.500] | +1.00 [+0.00, +2.33] | -13.056 | [-129.0, +31.605] | 0.56 | -0.179 [-2.170, +0.488] | -200.8 [-2595.1, +602.4] |
| Phi-3-Mini FP16 to INT8 | Sign agreement | -0.013 [-0.050, +0.023] | +1.00 [+0.00, +2.33] | -1.040 | [-3.241, +1.395] | 0.56 | -0.026 [-0.066, +0.012] | -16.000 [-59.979, +27.206] |
| Phi-3-Mini FP16 to INT8 | Hallucinated-driver rate | +0.004 [-0.027, +0.036] | +1.00 [+0.00, +2.33] | +0.350 | [-1.767, +2.418] | 0.56 | -0.008 [-0.044, +0.026] | +5.379 [-33.009, +43.211] |
| Phi-3-Mini FP16 to INT8 | Omitted-driver rate | +0.004 [-0.027, +0.036] | +1.00 [+0.00, +2.33] | +0.350 | [-1.767, +2.418] | 0.56 | -0.008 [-0.044, +0.026] | +5.379 [-33.009, +43.211] |
| Phi-3-Mini FP16 to INT4 | Rank agreement | -0.464 [-4.746, +0.616] | +3.67 [+1.33, +6.00] | -9.919 | [-122.7, +16.586] | 1.00 | -0.511 [-4.813, +0.562] | -6.985 [-71.393, +9.273] |
| Phi-3-Mini FP16 to INT4 | Sign agreement | +0.117 [+0.048, +0.183] | +3.67 [+1.33, +6.00] | +2.494 | [+0.872, +6.437] | 1.00 | +0.070 [-0.008, +0.143] | +1.756 [+0.718, +2.756] |
| Phi-3-Mini FP16 to INT4 | Hallucinated-driver rate | +0.123 [+0.079, +0.165] | +3.67 [+1.33, +6.00] | +2.620 | [+1.302, +6.499] | 1.00 | +0.076 [+0.020, +0.129] | +1.845 [+1.187, +2.485] |
| Phi-3-Mini FP16 to INT4 | Omitted-driver rate | +0.125 [+0.081, +0.167] | +3.67 [+1.33, +6.00] | +2.670 | [+1.337, +6.615] | 1.00 | +0.078 [+0.023, +0.131] | +1.880 [+1.222, +2.519] |
| Llama-3-8B FP16 to INT8 | Rank agreement | -0.063 [-0.688, +0.259] | +2.00 [+0.67, +3.67] | -1.202 | [-14.657, +5.843] | 0.93 | -0.115 [-0.742, +0.210] | -42.621 [-467.6, +175.7] |
| Llama-3-8B FP16 to INT8 | Sign agreement | -0.042 [-0.076, -0.011] | +2.00 [+0.67, +3.67] | -0.809 | [-2.010, -0.197] | 0.93 | -0.094 [-0.152, -0.043] | -28.681 [-51.539, -7.478] |
| Llama-3-8B FP16 to INT8 | Hallucinated-driver rate | -0.017 [-0.041, +0.006] | +2.00 [+0.67, +3.67] | -0.326 | [-1.058, +0.105] | 0.93 | -0.069 [-0.118, -0.026] | -11.566 [-27.832, +4.071] |
| Llama-3-8B FP16 to INT8 | Omitted-driver rate | -0.018 [-0.043, +0.005] | +2.00 [+0.67, +3.67] | -0.352 | [-1.108, +0.084] | 0.93 | -0.071 [-0.120, -0.027] | -12.498 [-29.055, +3.082] |
| Llama-3-8B FP16 to INT4 | Rank agreement | +0.627 [+0.069, +1.777] | -5.33 [-8.00, -3.00] |  |  | 0.00 | +0.766 [+0.200, +1.911] | +42.924 [+4.741, +121.6] |
| Llama-3-8B FP16 to INT4 | Sign agreement | -0.067 [-0.128, -0.010] | -5.33 [-8.00, -3.00] |  |  | 0.00 | +0.072 [-0.021, +0.175] | -4.564 [-8.755, -0.653] |
| Llama-3-8B FP16 to INT4 | Hallucinated-driver rate | +0.021 [-0.019, +0.059] | -5.33 [-8.00, -3.00] |  |  | 0.00 | +0.160 [+0.081, +0.251] | +1.414 [-1.280, +4.033] |
| Llama-3-8B FP16 to INT4 | Omitted-driver rate | +0.025 [-0.014, +0.063] | -5.33 [-8.00, -3.00] |  |  | 0.00 | +0.164 [+0.086, +0.256] | +1.731 [-0.978, +4.316] |

Relative drops are on the higher-is-better scale (rates as 1 minus rate), so a positive value is a loss. The ratio is defined only where the accuracy drop reaches the one-point floor; its interval is taken over the resamples in which it is defined, and the share of such resamples is shown. Perplexity rise from the Colab anchor (one value per build, so its own uncertainty is not included).
