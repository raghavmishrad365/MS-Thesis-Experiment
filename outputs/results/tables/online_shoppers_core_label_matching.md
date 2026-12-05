Label-matching accuracy with 95 percent bootstrap intervals (online_shoppers, core)

| Model | Precision | n | Label failed | Retries | Accuracy | Accuracy (failures as misses) | Majority-class rate | Most frequent answer |
|---|---|---|---|---|---|---|---|---|
| Phi-3-Mini | FP16 | 300 | 0 | 0 | 0.783 [0.733, 0.830] | 0.783 | 0.750 (No purchase) | No purchase (0.95) |
| Phi-3-Mini | INT8 | 300 | 0 | 0 | 0.773 [0.723, 0.820] | 0.773 | 0.750 (No purchase) | No purchase (0.96) |
| Phi-3-Mini | INT4 | 300 | 0 | 0 | 0.747 [0.697, 0.793] | 0.747 | 0.750 (No purchase) | No purchase (1.00) |
| Llama-3-8B | FP16 | 300 | 0 | 0 | 0.383 [0.330, 0.437] | 0.383 | 0.750 (No purchase) | Purchase (0.85) |
| Llama-3-8B | INT8 | 300 | 0 | 0 | 0.363 [0.310, 0.417] | 0.363 | 0.750 (No purchase) | Purchase (0.87) |
| Llama-3-8B | INT4 | 300 | 0 | 0 | 0.437 [0.383, 0.490] | 0.437 | 0.750 (No purchase) | Purchase (0.80) |
