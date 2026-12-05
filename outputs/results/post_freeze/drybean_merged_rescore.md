Dry Bean re-scored with perfectly correlated features as one feature, threshold 5 percent

| Scheme | Model | Precision | Rank agreement | Sign agreement | Hallucinated-driver rate | Omitted-driver rate |
|---|---|---|---|---|---|---|
| As in the study | Phi-3-Mini | FP16 | -0.497 | 0.755 | 0.579 | 0.667 |
| As in the study | Phi-3-Mini | INT8 | -0.477 | 0.755 | 0.583 | 0.670 |
| As in the study | Phi-3-Mini | INT4 | -0.540 | 0.742 | 0.659 | 0.739 |
| As in the study | Llama-3-8B | FP16 | 0.495 | 0.822 | 0.646 | 0.720 |
| As in the study | Llama-3-8B | INT8 | 0.477 | 0.795 | 0.648 | 0.722 |
| As in the study | Llama-3-8B | INT4 | -0.022 | 0.717 | 0.636 | 0.712 |
| ShapeFactor3 with Compactness | Phi-3-Mini | FP16 | 0.006 | 0.885 | 0.478 | 0.656 |
| ShapeFactor3 with Compactness | Phi-3-Mini | INT8 | 0.012 | 0.896 | 0.486 | 0.666 |
| ShapeFactor3 with Compactness | Phi-3-Mini | INT4 | 0.172 | 0.946 | 0.546 | 0.692 |
| ShapeFactor3 with Compactness | Llama-3-8B | FP16 | 0.366 | 0.822 | 0.597 | 0.720 |
| ShapeFactor3 with Compactness | Llama-3-8B | INT8 | 0.305 | 0.801 | 0.587 | 0.722 |
| ShapeFactor3 with Compactness | Llama-3-8B | INT4 | 0.163 | 0.745 | 0.595 | 0.712 |
| All three pairs | Phi-3-Mini | FP16 | -0.017 | 0.885 | 0.474 | 0.656 |
| All three pairs | Phi-3-Mini | INT8 | -0.030 | 0.896 | 0.480 | 0.666 |
| All three pairs | Phi-3-Mini | INT4 | 0.171 | 0.946 | 0.519 | 0.691 |
| All three pairs | Llama-3-8B | FP16 | 0.304 | 0.822 | 0.518 | 0.720 |
| All three pairs | Llama-3-8B | INT8 | 0.331 | 0.801 | 0.521 | 0.722 |
| All three pairs | Llama-3-8B | INT4 | -0.049 | 0.738 | 0.557 | 0.710 |
