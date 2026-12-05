Paired comparisons from FP16, Online Shoppers, core instances

| Comparison | Metric | Base | Compared | Difference [95% paired CI] | MDC | p (perm.) | p (Holm) | d_z |
|---|---|---|---|---|---|---|---|---|
| Phi-3-Mini FP16 to INT8 | Rank agreement | 0.044 | 0.051 | +0.007 [-0.017, +0.032] | 0.035 | 0.604 | 1.000 | +0.03 |
| Phi-3-Mini FP16 to INT8 | Sign agreement | 0.767 | 0.778 | +0.010 [-0.018, +0.038] | 0.039 | 0.472 | 1.000 | +0.02 |
| Phi-3-Mini FP16 to INT8 | Hallucinated-driver rate | 0.701 | 0.703 | +0.001 [-0.008, +0.011] | 0.013 | 0.887 | 1.000 | +0.02 |
| Phi-3-Mini FP16 to INT8 | Omitted-driver rate | 0.538 | 0.540 | +0.002 [-0.013, +0.017] | 0.021 | 0.887 | 1.000 | +0.01 |
| Phi-3-Mini FP16 to INT8 | Label accuracy | 0.783 | 0.773 | -0.010 [-0.023, +0.000] | 0.016 | 0.253 | 1.000 | -0.10 |
| Phi-3-Mini FP16 to INT8 | Rank agreement (top-five basis) (secondary) | -0.286 | -0.056 | defined on 7 and 6 instances only | | | | |
| Phi-3-Mini FP16 to INT8 | Balanced accuracy (secondary) | 0.576 | 0.556 | -0.020 [-0.045, +0.000] | 0.032 | 0.253 |  |  |
| Phi-3-Mini FP16 to INT8 | Kappa (stated against predicted label) (secondary) | 0.207 | 0.155 | -0.052 [-0.116, +0.000] | 0.082 | 0.253 |  |  |
| Phi-3-Mini FP16 to INT4 | Rank agreement | 0.044 | 0.064 | +0.020 [-0.022, +0.063] | 0.061 | 0.356 | 1.000 | +0.06 |
| Phi-3-Mini FP16 to INT4 | Sign agreement | 0.767 | 0.678 | -0.090 [-0.144, -0.036] | 0.078 | 0.001 | 0.022 | -0.25 |
| Phi-3-Mini FP16 to INT4 | Hallucinated-driver rate | 0.701 | 0.738 | +0.037 [+0.023, +0.050] | 0.019 | <0.001 | 0.002 | +0.31 |
| Phi-3-Mini FP16 to INT4 | Omitted-driver rate | 0.538 | 0.596 | +0.058 [+0.037, +0.078] | 0.030 | <0.001 | 0.002 | +0.28 |
| Phi-3-Mini FP16 to INT4 | Label accuracy | 0.783 | 0.747 | -0.037 [-0.060, -0.013] | 0.033 | 0.002 | 0.040 | -0.18 |
| Phi-3-Mini FP16 to INT4 | Rank agreement (top-five basis) (secondary) | -0.286 | -0.333 | defined on 7 and 3 instances only | | | | |
| Phi-3-Mini FP16 to INT4 | Balanced accuracy (secondary) | 0.576 | 0.498 | -0.078 [-0.122, -0.038] | 0.060 | <0.001 |  |  |
| Phi-3-Mini FP16 to INT4 | Kappa (stated against predicted label) (secondary) | 0.207 | -0.007 | -0.214 [-0.325, -0.107] | 0.155 | <0.001 |  |  |
| Llama-3-8B FP16 to INT8 | Rank agreement | -0.064 | -0.068 | -0.004 [-0.024, +0.015] | 0.028 | 0.699 | 1.000 | -0.02 |
| Llama-3-8B FP16 to INT8 | Sign agreement | 0.637 | 0.664 | +0.027 [+0.007, +0.047] | 0.029 | 0.009 | 0.132 | +0.09 |
| Llama-3-8B FP16 to INT8 | Hallucinated-driver rate | 0.707 | 0.702 | -0.005 [-0.012, +0.002] | 0.010 | 0.163 | 1.000 | -0.09 |
| Llama-3-8B FP16 to INT8 | Omitted-driver rate | 0.552 | 0.543 | -0.008 [-0.019, +0.002] | 0.015 | 0.171 | 1.000 | -0.10 |
| Llama-3-8B FP16 to INT8 | Label accuracy | 0.383 | 0.363 | -0.020 [-0.037, -0.007] | 0.023 | 0.033 | 0.392 | -0.14 |
| Llama-3-8B FP16 to INT8 | Rank agreement (top-five basis) (secondary) | -0.413 | -0.373 | +0.040 [-0.065, +0.135] | 0.142 | 0.495 |  | +0.47 |
| Llama-3-8B FP16 to INT8 | Balanced accuracy (secondary) | 0.580 | 0.567 | -0.013 [-0.025, -0.004] | 0.015 | 0.033 |  |  |
| Llama-3-8B FP16 to INT8 | Kappa (stated against predicted label) (secondary) | 0.089 | 0.073 | -0.016 [-0.031, -0.005] | 0.019 | 0.033 |  |  |
| Llama-3-8B FP16 to INT4 | Rank agreement | -0.064 | -0.024 | +0.040 [+0.004, +0.076] | 0.051 | 0.027 | 0.350 | +0.13 |
| Llama-3-8B FP16 to INT4 | Sign agreement | 0.637 | 0.679 | +0.042 [+0.006, +0.079] | 0.052 | 0.023 | 0.325 | +0.21 |
| Llama-3-8B FP16 to INT4 | Hallucinated-driver rate | 0.707 | 0.713 | +0.006 [-0.005, +0.018] | 0.016 | 0.304 | 1.000 | +0.06 |
| Llama-3-8B FP16 to INT4 | Omitted-driver rate | 0.552 | 0.563 | +0.011 [-0.006, +0.029] | 0.025 | 0.246 | 1.000 | +0.09 |
| Llama-3-8B FP16 to INT4 | Label accuracy | 0.383 | 0.437 | +0.053 [+0.030, +0.080] | 0.037 | <0.001 | 0.004 | +0.24 |
| Llama-3-8B FP16 to INT4 | Rank agreement (top-five basis) (secondary) | -0.413 | -0.439 | -0.026 [-0.190, +0.130] | 0.228 | 0.769 |  | +0.43 |
| Llama-3-8B FP16 to INT4 | Balanced accuracy (secondary) | 0.580 | 0.616 | +0.036 [+0.020, +0.054] | 0.025 | <0.001 |  |  |
| Llama-3-8B FP16 to INT4 | Kappa (stated against predicted label) (secondary) | 0.089 | 0.133 | +0.045 [+0.024, +0.070] | 0.033 | <0.001 |  |  |

Difference = compared minus base, on the metric's own scale (for the two rates a positive difference is worse). MDC = minimum detectable change at 80 percent power and a two-sided 5 percent level. p (Holm) adjusts the primary metrics over the whole table; secondary metrics are unadjusted. d_z = mean of per-instance differences over their standard deviation (per-instance rates; not defined for balanced accuracy and kappa).
