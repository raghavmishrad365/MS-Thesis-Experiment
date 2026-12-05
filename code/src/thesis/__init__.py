"""Experiment package: faithfulness of the explanations of quantized small language models.

Module map:

- data: dataset download, checksum verification, stratified splits (Phase 1).
- classifier: pilot of XGBoost, LightGBM and Random Forest, selection by validation AUC; Dry Bean default classifier (Phase 1, Phase 4 prep).
- reference: TreeSHAP reference attribution per test instance, driver sets at each threshold, full ranking, signs (Phase 2).
- instances: committed instance ids (core, cross-check, pilot pool) with the stratification rules (Phase 2).
- prompts: prompt rendering from feature values and predicted label (Phase 2).
- parser: rule-based extraction of ordered drivers and directions, alias table, label extraction (Phase 2).
- generation: llama.cpp runner with the shared decoding config, format check, one retry, resumable JSONL logs (Phase 2).
- environment: execution-environment record for every log (Phase 2).
- metrics: rank agreement, sign agreement, hallucinated and omitted driver rates, label matching, per instance (Phase 3).
- analysis: condition aggregation, bootstrap intervals, degradation curves and ratio with the floor (Phase 3, Phase 4).
- anchor: WikiText-2 perplexity capability anchor through the same llama.cpp build (Phase 2, Phase 3).
- smoke, quantize: Phase 1 model smoke tests and local quantization.
"""

__version__ = "0.2.0"
