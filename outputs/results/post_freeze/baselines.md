Random and constant top-five baselines on the core instances, threshold 5 percent

| Dataset | Baseline | Rank agreement | Sign agreement | Hallucinated-driver rate | Omitted-driver rate |
|---|---|---|---|---|---|
| Online Shoppers | Random five of 17 | -0.000 [-0.048, 0.047] | 0.501 [0.448, 0.557] | 0.809 [0.792, 0.826] | 0.705 [0.678, 0.731] |
| Online Shoppers | Constant top five | 0.655 [0.631, 0.681] | 0.630 [0.597, 0.657] | 0.467 [0.450, 0.483] | 0.176 [0.152, 0.200] |
| Dry Bean | Random five of 16 | -0.000 [-0.058, 0.055] | 0.501 [0.451, 0.552] | 0.605 [0.579, 0.630] | 0.688 [0.667, 0.707] |
| Dry Bean | Constant top five | 0.079 [0.054, 0.106] | 0.998 [0.995, 1.000] | 0.405 [0.388, 0.421] | 0.529 [0.516, 0.542] |

Random: mean over simulations with the 2.5 to 97.5 percentile range of the condition-level value. Constant top five: point value with the 1,000-resample bootstrap interval.
Online Shoppers constant list (training split, by mean |SHAP|): PageValues (decreases), Month (increases), ExitRates (increases), TrafficType (increases), ProductRelated (decreases).
Dry Bean constant list (training split, by mean |SHAP|): Compactness (increases), ConvexArea (increases), Perimeter (increases), AspectRation (increases), ShapeFactor1 (increases).
