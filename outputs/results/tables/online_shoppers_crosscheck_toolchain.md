Phi-3-Mini on the 200 cross-check instances: llama.cpp GGUF against transformers (unquantized and bitsandbytes), threshold 0.05, 95 percent bootstrap intervals

| Precision | Toolchain | n | Format failed | Rank agreement | Sign agreement | Hallucinated-driver rate | Omitted-driver rate | Label accuracy |
|---|---|---|---|---|---|---|---|---|
| 16-bit | GGUF FP16 | 200 | 0 | 0.063 [0.016, 0.117] | 0.760 [0.712, 0.807] | 0.703 [0.684, 0.721] | 0.545 [0.520, 0.569] | 0.785 [0.725, 0.840] |
| 16-bit | transformers FP16 | 200 | 0 | 0.192 [0.140, 0.241] | 0.755 [0.704, 0.809] | 0.751 [0.729, 0.773] | 0.619 [0.586, 0.652] | 0.635 [0.570, 0.700] |
| 8-bit | GGUF Q8_0 | 200 | 0 | 0.068 [0.016, 0.116] | 0.781 [0.734, 0.823] | 0.702 [0.682, 0.720] | 0.544 [0.517, 0.569] | 0.775 [0.715, 0.830] |
| 8-bit | bitsandbytes | 200 | 0 | 0.201 [0.141, 0.262] | 0.725 [0.661, 0.781] | 0.782 [0.760, 0.803] | 0.666 [0.635, 0.697] | 0.750 [0.690, 0.810] |
| 4-bit | GGUF Q4_K_M | 200 | 0 | 0.100 [0.049, 0.154] | 0.678 [0.624, 0.733] | 0.737 [0.715, 0.757] | 0.599 [0.568, 0.627] | 0.740 [0.680, 0.795] |
| 4-bit | bitsandbytes | 200 | 0 | 0.308 [0.251, 0.368] | 0.736 [0.673, 0.794] | 0.802 [0.782, 0.822] | 0.697 [0.667, 0.725] | 0.430 [0.365, 0.500] |

Always answering the majority prediction (No purchase) gives label accuracy 0.740 on these instances.

Whether the 95 percent intervals of each pair overlap

| Comparison | Rank agreement | Sign agreement | Hallucinated-driver rate | Omitted-driver rate | Label accuracy |
|---|---|---|---|---|---|
| Toolchain at 16-bit | separate | overlap | separate | separate | separate |
| Toolchain at 8-bit | separate | overlap | separate | separate | overlap |
| Toolchain at 4-bit | separate | overlap | separate | separate | separate |
| Quantization within llama.cpp, 8-bit | overlap | overlap | overlap | overlap | overlap |
| Quantization within llama.cpp, 4-bit | overlap | overlap | overlap | overlap | overlap |
| Quantization within transformers, 8-bit | overlap | overlap | overlap | overlap | overlap |
| Quantization within transformers, 4-bit | separate | overlap | separate | separate | separate |
