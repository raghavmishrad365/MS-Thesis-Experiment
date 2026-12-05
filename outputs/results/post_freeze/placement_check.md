Llama-3-8B INT8: study log (full GPU) against repeat runs (explanation prompt)

| Dataset | Repeat | Narratives | Identical text | GPU layers, study | GPU layers, repeat | Rank agreement | Sign agreement | Hallucinated-driver rate | Omitted-driver rate |
|---|---|---|---|---|---|---|---|---|---|
| Online Shoppers | placement | 300 | 124 (41.3%) | -1 | 32 | +0.001 [-0.014, +0.016] (p 1.000) | -0.010 [-0.028, +0.007] (p 1.000) | -0.002 [-0.008, +0.004] (p 1.000) | -0.004 [-0.013, +0.005] (p 1.000) |
| Online Shoppers | control | 50 | 41 (82.0%) | -1 | -1 | -0.008 [-0.020, +0.000] (p 1.000) | -0.009 [-0.052, +0.033] (p 1.000) | -0.004 [-0.012, +0.000] (p 1.000) | -0.006 [-0.020, +0.000] (p 1.000) |
| Dry Bean | placement | 200 | 76 (38.0%) | -1 | 32 | +0.003 [-0.024, +0.031] (p 1.000) | -0.001 [-0.025, +0.024] (p 1.000) | +0.001 [-0.007, +0.009] (p 1.000) | +0.001 [-0.005, +0.007] (p 1.000) |
| Dry Bean | control | 50 | 48 (96.0%) | -1 | -1 | -0.008 [-0.024, +0.000] (p 1.000) | +0.000 [-0.033, +0.034] (p 1.000) | +0.000 [+0.000, +0.000] (p 1.000) | +0.000 [+0.000, +0.000] (p 1.000) |
