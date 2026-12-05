# Local CPU smoke tests

Load-and-generate check for each GGUF build through llama-cpp-python on the local machine (Intel i5-1240P, 12 cores, 32 GB RAM, CPU only). Fixed 64-token greedy generation on an unrelated prompt; figures are for compute planning, not study results.

| Run at | Model | Precision | File | GB | Threads | Load s | Prompt tok | Gen tok | Gen s | Tok/s | Finish |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-08-27 20:29 | phi3_mini | FP16 | Phi-3-mini-4k-instruct-fp16.gguf | 7.64 | 12 | 2.6 | 31 | 64 | 16.9 | 3.78 | length |
| 2026-08-27 20:30 | phi3_mini | INT8 | Phi-3-mini-4k-instruct-Q8_0.gguf | 4.06 | 12 | 2.6 | 31 | 64 | 8.4 | 7.6 | length |
| 2026-08-27 20:30 | phi3_mini | INT4 | Phi-3-mini-4k-instruct-Q4_K_M.gguf | 2.40 | 12 | 3.5 | 31 | 64 | 5.4 | 11.89 | length |
| 2026-08-27 20:40 | llama3_8b | FP16 | Meta-Llama-3-8B-Instruct-fp16.gguf | 16.07 | 12 | 8.9 | 37 | 64 | 28.8 | 2.22 | length |
| 2026-08-27 20:41 | llama3_8b | INT8 | Meta-Llama-3-8B-Instruct-Q8_0.gguf | 8.54 | 12 | 9.6 | 37 | 64 | 15.5 | 4.13 | length |
| 2026-08-27 20:41 | llama3_8b | INT4 | Meta-Llama-3-8B-Instruct-Q4_K_M.gguf | 4.92 | 12 | 9.9 | 37 | 64 | 9.4 | 6.78 | length |

## Sample outputs

### phi3_mini FP16 (2026-08-27 20:29)

A bank might prefer to run a language model on its own hardware for several reasons. Firstly, it ensures data privacy and security, as sensitive financial information would not be exposed to third-party servers. Secondly, it provides greater control over the computational resources, allowing the bank to optimize performance and reduce laten

### phi3_mini INT8 (2026-08-27 20:30)

A bank might prefer to run a language model on its own hardware for several reasons. Firstly, it ensures data privacy and security, as sensitive financial information would not be exposed to third-party servers. Secondly, it provides greater control over the computational resources, allowing the bank to optimize performance and cost-

### phi3_mini INT4 (2026-08-27 20:30)

A bank might prefer to run a language model on its own hardware rather than through a hosted service for several reasons. Firstly, it enhances data security and privacy, as sensitive financial information can be kept within the bank's secure infrastructure, reducing the risk of data breaches. Secondly, it offers

### llama3_8b FP16 (2026-08-27 20:40)

A bank might prefer to run a language model on its own hardware rather than through a hosted service due to concerns over data security and compliance. By hosting the model on-premises, the bank can ensure that sensitive customer data remains within its own infrastructure, meeting regulatory requirements and minimizing the risk of data breaches or unauthorized access

### llama3_8b INT8 (2026-08-27 20:41)

A bank might prefer to run a language model on its own hardware rather than through a hosted service due to concerns over data security and compliance. By hosting the model on-premises, the bank can ensure that sensitive customer data remains within its own infrastructure, meeting regulatory requirements and minimizing the risk of data breaches or unauthorized access

### llama3_8b INT4 (2026-08-27 20:41)

A bank might prefer to run a language model on its own hardware rather than through a hosted service due to concerns over data security and control. By hosting the model on its own infrastructure, the bank can ensure that sensitive customer data is not transmitted to a third-party service, reducing the risk of data breaches and compliance issues.
