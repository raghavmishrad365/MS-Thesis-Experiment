Prompt tokens fed to Phi-3-Mini by llama.cpp (GGUF FP16) and by transformers for the same 200 cross-check prompts

| Prompt | Prompts | Identical token sequences | Identical rendered text | Mean tokens (GGUF) | Mean tokens (transformers) | Typical difference |
|---|---|---|---|---|---|---|
| explanation | 200 | 0 | 0 | 649.6 | 648.6 | GGUF [1] against transformers [] at position 0 (200 prompts) |
| label | 200 | 0 | 0 | 566.6 | 565.6 | GGUF [1] against transformers [] at position 0 (200 prompts) |

Chat template text identical in the GGUF metadata and the transformers tokenizer: False.
