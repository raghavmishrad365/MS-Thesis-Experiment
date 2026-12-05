Paired comparisons, Phi-3-Mini on the 200 cross-check instances

| Comparison | Metric | Base | Compared | Difference [95% paired CI] | MDC | p (perm.) | p (Holm) | d_z |
|---|---|---|---|---|---|---|---|---|
| GGUF FP16 to GGUF Q8_0 | Rank agreement | 0.063 | 0.068 | +0.005 [-0.025, +0.033] | 0.042 | 0.792 | 1.000 | +0.02 |
| GGUF FP16 to GGUF Q8_0 | Sign agreement | 0.760 | 0.781 | +0.021 [-0.011, +0.054] | 0.047 | 0.217 | 1.000 | +0.08 |
| GGUF FP16 to GGUF Q8_0 | Hallucinated-driver rate | 0.703 | 0.702 | -0.001 [-0.012, +0.009] | 0.015 | 1.000 | 1.000 | -0.01 |
| GGUF FP16 to GGUF Q8_0 | Omitted-driver rate | 0.545 | 0.544 | -0.002 [-0.018, +0.015] | 0.023 | 1.000 | 1.000 | +0.01 |
| GGUF FP16 to GGUF Q8_0 | Label accuracy | 0.785 | 0.775 | -0.010 [-0.025, +0.000] | 0.020 | 0.502 | 1.000 | -0.10 |
| GGUF FP16 to GGUF Q8_0 | Rank agreement (top-five basis) (secondary) | 0.000 | 0.222 | defined on 3 and 3 instances only | | | | |
| GGUF FP16 to GGUF Q8_0 | Balanced accuracy (secondary) | 0.587 | 0.567 | -0.019 [-0.049, +0.000] | 0.038 | 0.502 |  |  |
| GGUF FP16 to GGUF Q8_0 | Kappa (stated against predicted label) (secondary) | 0.237 | 0.187 | -0.049 [-0.127, +0.000] | 0.096 | 0.502 |  |  |
| GGUF FP16 to GGUF Q4_K_M | Rank agreement | 0.063 | 0.100 | +0.037 [-0.013, +0.089] | 0.073 | 0.160 | 1.000 | +0.11 |
| GGUF FP16 to GGUF Q4_K_M | Sign agreement | 0.760 | 0.678 | -0.082 [-0.147, -0.017] | 0.092 | 0.012 | 0.168 | -0.23 |
| GGUF FP16 to GGUF Q4_K_M | Hallucinated-driver rate | 0.703 | 0.737 | +0.034 [+0.017, +0.051] | 0.025 | <0.001 | 0.006 | +0.28 |
| GGUF FP16 to GGUF Q4_K_M | Omitted-driver rate | 0.545 | 0.599 | +0.054 [+0.027, +0.080] | 0.038 | <0.001 | 0.006 | +0.26 |
| GGUF FP16 to GGUF Q4_K_M | Label accuracy | 0.785 | 0.740 | -0.045 [-0.075, -0.020] | 0.041 | 0.003 | 0.056 | -0.22 |
| GGUF FP16 to GGUF Q4_K_M | Rank agreement (top-five basis) (secondary) | 0.000 | -0.667 | defined on 3 and 1 instances only | | | | |
| GGUF FP16 to GGUF Q4_K_M | Balanced accuracy (secondary) | 0.587 | 0.500 | -0.087 [-0.141, -0.037] | 0.074 | 0.003 |  |  |
| GGUF FP16 to GGUF Q4_K_M | Kappa (stated against predicted label) (secondary) | 0.237 | 0.000 | -0.237 [-0.368, -0.105] | 0.187 | 0.003 |  |  |
| transformers FP16 to bitsandbytes 8-bit | Rank agreement | 0.192 | 0.201 | +0.009 [-0.047, +0.064] | 0.080 | 0.785 | 1.000 | +0.02 |
| transformers FP16 to bitsandbytes 8-bit | Sign agreement | 0.755 | 0.725 | -0.030 [-0.084, +0.021] | 0.075 | 0.268 | 1.000 | -0.10 |
| transformers FP16 to bitsandbytes 8-bit | Hallucinated-driver rate | 0.751 | 0.782 | +0.031 [+0.015, +0.047] | 0.023 | <0.001 | 0.011 | +0.26 |
| transformers FP16 to bitsandbytes 8-bit | Omitted-driver rate | 0.619 | 0.666 | +0.047 [+0.023, +0.072] | 0.035 | <0.001 | 0.011 | +0.25 |
| transformers FP16 to bitsandbytes 8-bit | Label accuracy | 0.635 | 0.750 | +0.115 [+0.060, +0.170] | 0.076 | <0.001 | 0.003 | +0.29 |
| transformers FP16 to bitsandbytes 8-bit | Rank agreement (top-five basis) (secondary) | -0.111 | -0.333 | defined on 3 and 2 instances only | | | | |
| transformers FP16 to bitsandbytes 8-bit | Balanced accuracy (secondary) | 0.728 | 0.781 | +0.053 [+0.002, +0.100] | 0.069 | 0.042 |  |  |
| transformers FP16 to bitsandbytes 8-bit | Kappa (stated against predicted label) (secondary) | 0.325 | 0.464 | +0.139 [+0.052, +0.223] | 0.121 | 0.001 |  |  |
| transformers FP16 to bitsandbytes 4-bit | Rank agreement | 0.192 | 0.308 | +0.116 [+0.056, +0.175] | 0.086 | <0.001 | 0.004 | +0.27 |
| transformers FP16 to bitsandbytes 4-bit | Sign agreement | 0.755 | 0.736 | -0.019 [-0.069, +0.030] | 0.070 | 0.456 | 1.000 | -0.08 |
| transformers FP16 to bitsandbytes 4-bit | Hallucinated-driver rate | 0.751 | 0.802 | +0.051 [+0.034, +0.069] | 0.025 | <0.001 | 0.003 | +0.41 |
| transformers FP16 to bitsandbytes 4-bit | Omitted-driver rate | 0.619 | 0.697 | +0.078 [+0.052, +0.105] | 0.037 | <0.001 | 0.003 | +0.39 |
| transformers FP16 to bitsandbytes 4-bit | Label accuracy | 0.635 | 0.430 | -0.205 [-0.265, -0.150] | 0.082 | <0.001 | 0.003 | -0.49 |
| transformers FP16 to bitsandbytes 4-bit | Rank agreement (top-five basis) (secondary) | -0.111 | nan | defined on 3 and 0 instances only | | | | |
| transformers FP16 to bitsandbytes 4-bit | Balanced accuracy (secondary) | 0.728 | 0.590 | -0.139 [-0.184, -0.094] | 0.064 | <0.001 |  |  |
| transformers FP16 to bitsandbytes 4-bit | Kappa (stated against predicted label) (secondary) | 0.325 | 0.108 | -0.217 [-0.294, -0.145] | 0.107 | <0.001 |  |  |
| GGUF FP16 to transformers FP16 | Rank agreement | 0.063 | 0.192 | +0.129 [+0.067, +0.189] | 0.087 | <0.001 | 0.003 | +0.29 |
| GGUF FP16 to transformers FP16 | Sign agreement | 0.760 | 0.755 | -0.005 [-0.073, +0.063] | 0.096 | 0.871 | 1.000 | -0.06 |
| GGUF FP16 to transformers FP16 | Hallucinated-driver rate | 0.703 | 0.751 | +0.048 [+0.026, +0.070] | 0.031 | <0.001 | 0.003 | +0.30 |
| GGUF FP16 to transformers FP16 | Omitted-driver rate | 0.545 | 0.619 | +0.074 [+0.040, +0.108] | 0.048 | <0.001 | 0.003 | +0.31 |
| GGUF FP16 to transformers FP16 | Label accuracy | 0.785 | 0.635 | -0.150 [-0.250, -0.050] | 0.141 | 0.005 | 0.073 | -0.21 |
| GGUF FP16 to transformers FP16 | Rank agreement (top-five basis) (secondary) | 0.000 | -0.111 | defined on 3 and 3 instances only | | | | |
| GGUF FP16 to transformers FP16 | Balanced accuracy (secondary) | 0.587 | 0.728 | +0.142 [+0.070, +0.213] | 0.102 | 0.033 |  |  |
| GGUF FP16 to transformers FP16 | Kappa (stated against predicted label) (secondary) | 0.237 | 0.325 | +0.089 [-0.075, +0.250] | 0.232 | 0.506 |  |  |
| GGUF Q8_0 to bitsandbytes 8-bit | Rank agreement | 0.068 | 0.201 | +0.133 [+0.070, +0.195] | 0.089 | <0.001 | 0.006 | +0.29 |
| GGUF Q8_0 to bitsandbytes 8-bit | Sign agreement | 0.781 | 0.725 | -0.056 [-0.128, +0.012] | 0.100 | 0.103 | 1.000 | -0.16 |
| GGUF Q8_0 to bitsandbytes 8-bit | Hallucinated-driver rate | 0.702 | 0.782 | +0.080 [+0.058, +0.103] | 0.032 | <0.001 | 0.003 | +0.49 |
| GGUF Q8_0 to bitsandbytes 8-bit | Omitted-driver rate | 0.544 | 0.666 | +0.123 [+0.089, +0.157] | 0.049 | <0.001 | 0.003 | +0.48 |
| GGUF Q8_0 to bitsandbytes 8-bit | Label accuracy | 0.775 | 0.750 | -0.025 [-0.110, +0.060] | 0.123 | 0.662 | 1.000 | -0.04 |
| GGUF Q8_0 to bitsandbytes 8-bit | Rank agreement (top-five basis) (secondary) | 0.222 | -0.333 | defined on 3 and 2 instances only | | | | |
| GGUF Q8_0 to bitsandbytes 8-bit | Balanced accuracy (secondary) | 0.567 | 0.781 | +0.214 [+0.140, +0.284] | 0.103 | <0.001 |  |  |
| GGUF Q8_0 to bitsandbytes 8-bit | Kappa (stated against predicted label) (secondary) | 0.187 | 0.464 | +0.277 [+0.106, +0.434] | 0.235 | 0.025 |  |  |
| GGUF Q4_K_M to bitsandbytes 4-bit | Rank agreement | 0.100 | 0.308 | +0.208 [+0.138, +0.276] | 0.098 | <0.001 | 0.003 | +0.43 |
| GGUF Q4_K_M to bitsandbytes 4-bit | Sign agreement | 0.678 | 0.736 | +0.058 [-0.013, +0.127] | 0.100 | 0.109 | 1.000 | +0.16 |
| GGUF Q4_K_M to bitsandbytes 4-bit | Hallucinated-driver rate | 0.737 | 0.802 | +0.065 [+0.044, +0.086] | 0.030 | <0.001 | 0.003 | +0.42 |
| GGUF Q4_K_M to bitsandbytes 4-bit | Omitted-driver rate | 0.599 | 0.697 | +0.098 [+0.066, +0.130] | 0.045 | <0.001 | 0.003 | +0.40 |
| GGUF Q4_K_M to bitsandbytes 4-bit | Label accuracy | 0.740 | 0.430 | -0.310 [-0.425, -0.195] | 0.165 | <0.001 | 0.003 | -0.37 |
| GGUF Q4_K_M to bitsandbytes 4-bit | Rank agreement (top-five basis) (secondary) | -0.667 | nan | defined on 1 and 0 instances only | | | | |
| GGUF Q4_K_M to bitsandbytes 4-bit | Balanced accuracy (secondary) | 0.500 | 0.590 | +0.090 [+0.038, +0.138] | 0.072 | 0.238 |  |  |
| GGUF Q4_K_M to bitsandbytes 4-bit | Kappa (stated against predicted label) (secondary) | 0.000 | 0.108 | +0.108 [+0.043, +0.177] | 0.095 | 0.412 |  |  |

Difference = compared minus base, on the metric's own scale (for the two rates a positive difference is worse). MDC = minimum detectable change at 80 percent power and a two-sided 5 percent level. p (Holm) adjusts the primary metrics over the whole table; secondary metrics are unadjusted. d_z = mean of per-instance differences over their standard deviation (per-instance rates; not defined for balanced accuracy and kappa).
