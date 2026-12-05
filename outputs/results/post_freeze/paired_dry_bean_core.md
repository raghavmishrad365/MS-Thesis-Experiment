Paired comparisons from FP16, Dry Bean, core instances

| Comparison | Metric | Base | Compared | Difference [95% paired CI] | MDC | p (perm.) | p (Holm) | d_z |
|---|---|---|---|---|---|---|---|---|
| Phi-3-Mini FP16 to INT8 | Rank agreement | -0.497 | -0.477 | +0.020 [-0.014, +0.056] | 0.049 | 0.279 | 1.000 | +0.08 |
| Phi-3-Mini FP16 to INT8 | Sign agreement | 0.755 | 0.755 | +0.000 [-0.038, +0.038] | 0.054 | 1.000 | 1.000 | -0.03 |
| Phi-3-Mini FP16 to INT8 | Hallucinated-driver rate | 0.579 | 0.583 | +0.004 [-0.010, +0.018] | 0.020 | 0.676 | 1.000 | +0.04 |
| Phi-3-Mini FP16 to INT8 | Omitted-driver rate | 0.667 | 0.670 | +0.003 [-0.008, +0.014] | 0.016 | 0.676 | 1.000 | +0.05 |
| Phi-3-Mini FP16 to INT8 | Label accuracy | 0.100 | 0.100 | +0.000 [+0.000, +0.000] | 0.000 | 1.000 | 1.000 |  |
| Phi-3-Mini FP16 to INT8 | Rank agreement (top-five basis) (secondary) | 0.000 | -0.167 | defined on 1 and 2 instances only | | | | |
| Phi-3-Mini FP16 to INT8 | Balanced accuracy (secondary) | 0.143 | 0.143 | +0.000 [+0.000, +0.000] | 0.000 | 1.000 |  |  |
| Phi-3-Mini FP16 to INT8 | Kappa (stated against predicted label) (secondary) | 0.000 | 0.000 | +0.000 [+0.000, +0.000] | 0.000 | 1.000 |  |  |
| Phi-3-Mini FP16 to INT4 | Rank agreement | -0.497 | -0.540 | -0.043 [-0.090, +0.003] | 0.067 | 0.078 | 1.000 | -0.14 |
| Phi-3-Mini FP16 to INT4 | Sign agreement | 0.755 | 0.742 | -0.013 [-0.067, +0.041] | 0.077 | 0.621 | 1.000 | -0.08 |
| Phi-3-Mini FP16 to INT4 | Hallucinated-driver rate | 0.579 | 0.659 | +0.080 [+0.056, +0.103] | 0.034 | <0.001 | 0.002 | +0.50 |
| Phi-3-Mini FP16 to INT4 | Omitted-driver rate | 0.667 | 0.739 | +0.072 [+0.052, +0.091] | 0.028 | <0.001 | 0.002 | +0.57 |
| Phi-3-Mini FP16 to INT4 | Label accuracy | 0.100 | 0.100 | +0.000 [+0.000, +0.000] | 0.000 | 1.000 | 1.000 |  |
| Phi-3-Mini FP16 to INT4 | Rank agreement (top-five basis) (secondary) | 0.000 | -0.667 | defined on 1 and 1 instances only | | | | |
| Phi-3-Mini FP16 to INT4 | Balanced accuracy (secondary) | 0.143 | 0.143 | +0.000 [+0.000, +0.000] | 0.000 | 1.000 |  |  |
| Phi-3-Mini FP16 to INT4 | Kappa (stated against predicted label) (secondary) | 0.000 | 0.000 | +0.000 [+0.000, +0.000] | 0.000 | 1.000 |  |  |
| Llama-3-8B FP16 to INT8 | Rank agreement | 0.495 | 0.477 | -0.018 [-0.052, +0.019] | 0.050 | 0.347 | 1.000 | -0.07 |
| Llama-3-8B FP16 to INT8 | Sign agreement | 0.822 | 0.795 | -0.027 [-0.053, +0.000] | 0.039 | 0.060 | 0.968 | -0.12 |
| Llama-3-8B FP16 to INT8 | Hallucinated-driver rate | 0.646 | 0.648 | +0.002 [-0.006, +0.010] | 0.011 | 0.804 | 1.000 | +0.04 |
| Llama-3-8B FP16 to INT8 | Omitted-driver rate | 0.720 | 0.722 | +0.002 [-0.005, +0.008] | 0.009 | 0.804 | 1.000 | +0.03 |
| Llama-3-8B FP16 to INT8 | Label accuracy | 0.135 | 0.135 | +0.000 [+0.000, +0.000] | 0.000 | 1.000 | 1.000 |  |
| Llama-3-8B FP16 to INT8 | Rank agreement (top-five basis) (secondary) | 0.000 | 0.000 | defined on 1 and 1 instances only | | | | |
| Llama-3-8B FP16 to INT8 | Balanced accuracy (secondary) | 0.143 | 0.143 | +0.000 [+0.000, +0.000] | 0.000 | 1.000 |  |  |
| Llama-3-8B FP16 to INT8 | Kappa (stated against predicted label) (secondary) | 0.000 | 0.000 | +0.000 [+0.000, +0.000] | 0.000 | 1.000 |  |  |
| Llama-3-8B FP16 to INT4 | Rank agreement | 0.495 | -0.022 | -0.517 [-0.604, -0.428] | 0.126 | <0.001 | 0.002 | -0.81 |
| Llama-3-8B FP16 to INT4 | Sign agreement | 0.822 | 0.717 | -0.105 [-0.156, -0.056] | 0.071 | <0.001 | 0.002 | -0.36 |
| Llama-3-8B FP16 to INT4 | Hallucinated-driver rate | 0.646 | 0.636 | -0.010 [-0.027, +0.007] | 0.025 | 0.300 | 1.000 | -0.08 |
| Llama-3-8B FP16 to INT4 | Omitted-driver rate | 0.720 | 0.712 | -0.008 [-0.022, +0.006] | 0.019 | 0.300 | 1.000 | -0.07 |
| Llama-3-8B FP16 to INT4 | Label accuracy | 0.135 | 0.190 | +0.055 [-0.025, +0.135] | 0.110 | 0.207 | 1.000 | +0.10 |
| Llama-3-8B FP16 to INT4 | Rank agreement (top-five basis) (secondary) | 0.000 | nan | defined on 1 and 0 instances only | | | | |
| Llama-3-8B FP16 to INT4 | Balanced accuracy (secondary) | 0.143 | 0.148 | +0.005 [+0.000, +0.018] | 0.015 | 0.887 |  |  |
| Llama-3-8B FP16 to INT4 | Kappa (stated against predicted label) (secondary) | 0.000 | 0.007 | +0.007 [-0.002, +0.021] | 0.018 | 0.891 |  |  |

Difference = compared minus base, on the metric's own scale (for the two rates a positive difference is worse). MDC = minimum detectable change at 80 percent power and a two-sided 5 percent level. p (Holm) adjusts the primary metrics over the whole table; secondary metrics are unadjusted. d_z = mean of per-instance differences over their standard deviation (per-instance rates; not defined for balanced accuracy and kappa).
