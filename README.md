# Experiments - Does Compression Break Explanations? The Effect of Quantization and Local Deployment on the Faithfulness of Small-LLM Explanations

Code, configuration, data and outputs of the experiments for the MSc thesis "Does Compression Break Explanations? The Effect of Quantization and Local Deployment on the Faithfulness of Small-LLM Explanations" (Raghav Mishra, Liverpool John Moores University, M.Sc. Machine Learning and Artificial Intelligence; supervisor Dr. Gunjan Chhabra).

Section, table, figure and appendix numbers in this file refer to thesis

## 1. Introduction

### 1.1 Aim (thesis Section 1.3)

> The aim of this study is to measure the faithfulness of natural-language explanations written by locally deployed small language models as a function of numeric precision of the models, when quantized from FP16 to INT8 and INT4, and to investigate whether routine checks of a quantized model (i.e. label-matching accuracy and perplexity) can detect any change in the faithfulness of explanations.

### 1.2 Research questions (thesis Section 1.4)

- RQ1. Does the faithfulness of natural-language explanations produced by a small language model degrade when the model is quantized from FP16 to INT8 and INT4?
- RQ2. Does explanation faithfulness degrade at the same rate as task accuracy, faster, or slower, as numeric precision is reduced?
- RQ3. Do the degradation patterns observed on a binary classification task hold in a multi-class setting?
- RQ4. Which dimension of faithfulness breaks first as precision is reduced: rank order, direction, hallucinated drivers, or omitted drivers?

### 1.3 Study design (thesis Section 3.2)

Two small language models, Phi-3-mini-4k-instruct and Meta-Llama-3-8B-Instruct, explain the predictions of a LightGBM classifier at three precision levels: FP16, INT8 (llama.cpp type Q8_0) and INT4 (Q4_K_M). Each narrative is compared with the classifier's exact TreeSHAP attributions, which the models never see. Every precision level explains the same instances with the same prompt, parser and decoding settings, so every comparison between levels is paired.

The study measures four faithfulness metrics (rank agreement, sign agreement, hallucinated-driver rate, omitted-driver rate) and label-matching accuracy, with WikiText-2 perplexity as a capability anchor. The arms follow Table 3.1:

| Arm | Dataset | Models | Precision levels | Instances per condition | Research questions |
|---|---|---|---|---|---|
| Core sweep | Online Shoppers | Phi-3-Mini, Llama-3-8B | FP16, INT8, INT4 (llama.cpp GGUF) | 300 | RQ1, RQ2, RQ4 |
| Multi-class robustness check | Dry Bean | Phi-3-Mini, Llama-3-8B | FP16, INT8, INT4 (llama.cpp GGUF) | 200 | RQ3 |
| Toolchain cross-check | Online Shoppers | Phi-3-Mini | bitsandbytes 8-bit and 4-bit; transformers FP16 (added after the freeze) | 200 (subset of the core 300) | RQ3 (second toolchain) |
| Capability anchor | WikiText-2 test set | Phi-3-Mini, Llama-3-8B | FP16, INT8, INT4 (llama.cpp GGUF) | 32 windows of 512 tokens | RQ2 |

### 1.4 Where each part of the thesis comes from

| Thesis  | Scripts | Outputs |
|---|---|---|
| 3.3 Datasets and Splits; 4.2 | `prepare_data.py` | `data/processed/<dataset>/`, `data/CHECKSUMS.md` |
| 3.4 Classifier Pilot and Deterministic Reference Attribution (Figures 3.2, 3.3) | `run_pilot.py`, `train_dry_bean.py`, `build_reference.py`, `make_pilot_figures.py` | `outputs/results/pilot_online_shoppers.json`, `outputs/results/dry_bean_classifier.json`, `outputs/classifier/`, `outputs/reference/` |
| 3.5 Models, Quantization and Hardware (Tables 3.4 to 3.6) | `quantize_models.py`, `smoke_test_models.py`, `model_metadata.py`, `update_model_readme.py` | `outputs/results/model_builds.json`, `model_builds_colab.json`, `smoke_tests.json`, `model_metadata.json`, `models/README.md` |
| 3.6 Instance Selection | `select_instances.py` | `data/processed/<dataset>/instances_*.json` |
| 3.7 Prompt Design and Generation Protocol; Appendix B | `run_generation.py`, `colab_run.py` | `configs/prompts/`, `outputs/logs/` |
| 3.8 Parsing and Validation; 4.6; Appendix C | `build_validation_subset.py`, `parser_agreement.py`, `build_blind_validation.py`, `parser_agreement_blind.py`, `build_untidy_validation.py`, `parser_agreement_untidy.py` | `configs/parser_rules.yaml`, `outputs/validation/` |
| 3.9 Evaluation Metrics and Analysis (Figure 3.4) | `score_condition.py`, `run_anchor.py`, `paired_analysis.py`, `baselines.py`, `make_draft_figures.py` | `outputs/results/scores/`, `outputs/results/anchor/`, `outputs/results/post_freeze/` |
| 3.10 Reproducibility and Environment Logging; Appendices D and E | `src/thesis/environment.py` | `configs/experiment.yaml`, the header record of every log |
| 3.12 Changes after the Freeze | the post-freeze scripts (Section 6 below) | `configs/post_freeze.yaml`, `outputs/results/post_freeze/` |
| 4.2 and 4.3 (Figures 4.1 to 4.3); Appendix H | `eda.py` | `outputs/results/eda/`, `outputs/figures/eda_*.png` |
| 5.2 to 5.5 (Figures 5.1 to 5.4) | `build_results_tables.py`, `make_degradation_figure.py`, `paired_analysis.py`, `baselines.py`, `identified_drivers.py` | `outputs/results/tables/`, `outputs/results/post_freeze/`, `outputs/figures/` |
| 5.6 Toolchain Cross-check | `crosscheck_comparison.py`, `prompt_token_diff.py` | `outputs/results/scores/online_shoppers__phi3_mini__crosscheck_toolchain.json`, `outputs/results/post_freeze/prompt_token_diff.*` |
| 5.7 Sensitivity Analyses | `drybean_merged_rescore.py`, `untidy_counts.py`, `untidy_exclusion_check.py`, `placement_check.py` | `outputs/results/post_freeze/`, `outputs/results/tables/*_sensitivity.*` |
| Appendix G | `per_instance_changes.py` | `outputs/results/tables/*_per_instance_changes.*` |
| Appendix I | `tools/experiment_submission/` (outside this folder) | `Submission/Experiment.zip` |

Figures 3.1, 3.5 and F.1 are diagrams drawn outside this folder (`Dissertation/Figures/`).

## 2. Folder layout

| Path | Contents |
|---|---|
| `configs/experiment.yaml` | Every parameter of the study: seed, datasets and splits, classifier, reference attribution, instance selection, models and builds, generation and decoding, parser, analysis, cross-check, capability anchor. Frozen at the Phase 2 freeze |
| `configs/parser_rules.yaml` | Parser rules and alias table (Appendix C). Frozen |
| `configs/prompts/` | Prompt templates and feature descriptions. The study uses the explanation template v0.1 and the label-matching template v0.3 (Appendix B); earlier label versions are kept for the record. Frozen |
| `configs/post_freeze.yaml` | Settings of the analyses added after the freeze, kept apart so that `experiment.yaml` never changes |
| `data/raw/` | The two UCI datasets as downloaded and the WikiText-2 test split; checksums in `data/CHECKSUMS.md` |
| `data/processed/` | Stratified train, validation and test splits, their manifests, and the committed instance ids (`instances_core.json`, and for Online Shoppers also `instances_pilot.json` and `instances_crosscheck.json`) |
| `models/` | GGUF model files (gitignored). Sources, sizes and SHA-256 hashes in `models/README.md` |
| `src/thesis/` | The Python package: data, classifier, reference, instances, prompts, generation (llama.cpp and the transformers engine), parser, metrics, analysis, capability anchor, Colab helpers, environment record |
| `scripts/` | Command-line entry points, one per step (Sections 5 and 6 below) |
| `notebooks/` | Colab T4 notebooks for the GPU runs and the bitsandbytes cross-check, generated by the `make_colab_*` scripts. The run notebooks (`colab_*_run.ipynb`) are gitignored |
| `outputs/logs/` | One JSONL log per condition and prompt kind, named `<dataset>__<model>__<precision>__<instances>__<kind>.jsonl`; superseded logs keep the prefix `_superseded_` |
| `outputs/reference/` | TreeSHAP reference attribution for every test instance, and a summary per dataset |
| `outputs/classifier/` | The two trained LightGBM models |
| `outputs/results/` | Pilot and build records, `scores/` (per condition), `tables/` (across conditions), `anchor/` (capability anchor), `eda/`, `post_freeze/` |
| `outputs/validation/` | Parser validation samples, annotation sheets and agreement reports: the first validation subset, `blind/`, `untidy/`, `untidy_fresh/` |
| `outputs/figures/` | Generated figures; the versions used in the thesis are copied to `Dissertation/Figures/` |
| `tests/` | pytest suite (Section 3 below) |

## 3. Environment (thesis Sections 3.5 and 3.10)

The code base is a Python 3.11 package managed by uv, with every library pinned in `requirements.txt` (llama-cpp-python 0.3.19, the CPU wheel, among them).

```
cd Experiments
uv python install 3.11
uv venv --python 3.11 .venv
uv pip sync requirements.txt
uv run pytest -q
```

Run every script from `Experiments/` with `uv run python scripts/<name>.py`, so that the pinned interpreter is used. `requirements.txt` is compiled from `requirements.in`; recompile it only on purpose and commit the change. `requirements-colab.in` lists the packages of the Colab side (transformers, accelerate, bitsandbytes, llama-cpp-python and a few helpers). `scripts/make_colab_bundle.py` pins them to the local versions for each run, and on Colab llama-cpp-python 0.3.19 is installed as its CUDA build.

The test suite covers the data splits, the reference records, the instance selection, the parser, the metrics, the model overrides, the spot check and the Colab tooling. 38 tests passed at the freeze and 39 pass at the end of the study (Section 3.10; last run on 5 December 2026: 39 passed).

## 4. Where the runs happened (thesis Section 3.5)

- Local laptop (Intel Core i5-1240P, 12 cores, 16 threads, 32 GB RAM, RTX 3050 Laptop GPU with 4 GB, Windows 11): the classifier, TreeSHAP, the model builds, the pipeline pilot, the label checks, the smoke tests and every analysis, all on the CPU. The 4 GB GPU cannot hold the FP16 weights of either model.
- Google Colab T4 (16 GB): since 14 October 2026, every study condition, the capability anchor and the toolchain cross-check, using the same llama.cpp release built for CUDA. Every build ran fully on the GPU except Llama-3-8B at FP16 (16.07 GB), which ran with 32 GPU layers and the rest on the Colab CPU; the placement check in Section 5.7 tests that difference at INT8.

The Colab runs are driven by `scripts/colab_run.py`, in one of two ways:

- From VS Code with the Google Colab extension, without GitHub (the route used for the study): `scripts/make_colab_bundle.py` packs a frozen bundle, `notebooks/colab_vscode.ipynb` runs it on the T4, outputs are saved to Google Drive, and `scripts/import_colab_outputs.py` is the only way they enter `outputs/`.
- From a clone of the repository (`notebooks/colab_runner.ipynb`, `--sync github`), which commits the outputs after every chunk.

The study queue, the anchor and the cross-check refuse to run from a bundle that does not match the `freeze-phase2` tag.

## 5. Running the pipeline in order (thesis Appendix I, Table I.2)

All commands run from `Experiments/`. The FP16 GGUF files must first be placed in `models/` (sources and hashes in `models/README.md`).

| Step | Command | Writes | Thesis |
|---|---|---|---|
| 1 | `uv run python scripts/prepare_data.py` | Stratified splits and manifests | 3.3 |
| 2 | `uv run python scripts/run_pilot.py` | Classifier pilot record and the Online Shoppers model | 3.4 |
| 3 | `uv run python scripts/quantize_models.py phi3_mini` (then `llama3_8b`); `uv run python scripts/smoke_test_models.py` | Q8_0 and Q4_K_M builds; build and smoke-test records | 3.5 |
| 4 | `uv run python scripts/train_dry_bean.py`; `uv run python scripts/build_reference.py --dataset all`; `uv run python scripts/select_instances.py` | Dry Bean model, TreeSHAP reference, instance ids | 3.4, 3.6 |
| 5 | On Colab: `python scripts/colab_run.py all` (the 12 study conditions, then the anchor, then the cross-check). One condition locally: `uv run python scripts/run_generation.py --dataset online_shoppers --model phi3_mini --precision INT8 --instances core` | Generation logs, one per condition and prompt kind | 3.7 |
| 6 | On Colab: `python scripts/colab_run.py anchor`. Locally: `uv run python scripts/run_anchor.py --model phi3_mini --precision INT4` | WikiText-2 perplexity at each precision (`capability_anchor_colab.json` for the study, `capability_anchor.json` for the local CPU) | 3.9.5, 5.3 |
| 7 | `uv run python scripts/score_condition.py --all` | Scores per condition | 3.9 |
| 8 | `uv run python scripts/build_results_tables.py --dataset online_shoppers --instances core` (and `--dataset dry_bean`); `uv run python scripts/make_degradation_figure.py` | Results tables and Figures 5.1 to 5.4 | 5.2 to 5.5 |
| 9 | `build_validation_subset.py`, `parser_agreement.py`, `build_blind_validation.py`, `parser_agreement_blind.py`, `build_untidy_validation.py`, `parser_agreement_untidy.py` | Validation samples, annotation sheets, agreement reports | 3.8, 4.6 |
| 10 | The post-freeze analyses (Section 6 below) | `outputs/results/post_freeze/` | 3.12, Chapter 5 |
| 11 | `eda.py`, `data_overview.py`, `make_pilot_figures.py`, `make_draft_figures.py`, `model_metadata.py` | Exploratory analysis, data overview for the presentation, figures, model description | 3.4, 3.5, 3.9.1, 4.2, 4.3 |

## 6. The freeze and the analyses added after it (thesis Sections 3.2 and 3.12)

Phase 2 ended with a frozen specification, tagged `freeze-phase2` on 14 October 2026. After the tag, the prompt templates, parser rules, alias table, thresholds, decoding configuration and instance ids did not change, and neither did any generated narrative.

The analyses added after the freeze read the existing logs and score files and take their settings from `configs/post_freeze.yaml`. They are reported in the thesis as additions:

| Script | What it adds | Thesis |
|---|---|---|
| `paired_analysis.py` | Paired intervals, permutation tests, Holm adjustment, minimum detectable changes, degradation ratios | 3.9.6, Chapter 5 |
| `baselines.py` | Random and constant top-five baselines for the four metrics | 3.9.7, 5.2 (Table 5.2), 5.5 |
| `crosscheck_comparison.py` | GGUF against bitsandbytes and transformers FP16 on the same 200 instances | 5.6 |
| `prompt_token_diff.py` | Token sequences the two toolchains feed Phi-3-Mini for the same prompt (three sides: `--side gguf`, `--side hf` in a throwaway environment with the transformers version of the Colab run, then `--side compare`; commands in its docstring) | 5.6 |
| `build_blind_validation.py`, `parser_agreement_blind.py` | Blind parser validation on a fresh sample | 3.8, 4.6 |
| `build_untidy_validation.py`, `parser_agreement_untidy.py` | Validation sample of the untidy narratives | 3.8, 5.7 |
| `untidy_counts.py`, `untidy_exclusion_check.py` | How many narratives are untidy, and the paired changes without them | 5.7 |
| `drybean_merged_rescore.py` | Dry Bean re-scored with perfectly correlated features as one feature | 3.9.7, 5.7 |
| `select_placement_instances.py`, `placement_check.py` (with `colab_run.py placement`) | Llama-3-8B INT8 with the FP16 GPU layer count, and a control at the study's placement | 3.5, 5.7 |
| `identified_drivers.py` | The counts behind the two membership rates | Chapter 5 |
| `per_instance_changes.py` | Whether a change in a mean is spread over many instances or concentrated on a few | Appendix G |
| `eda.py`, `model_metadata.py` | Exploratory data analysis and the model description table | 4.2, 4.3, 3.5 |

## 7. Other scripts

| Script | Purpose |
|---|---|
| `apply_annotation_prefill.py`, `mark_spot_check.py` | First parser validation: write pre-annotation into the annotation sheet for the author to check, and mark the author's spot check (decision 17) |
| `run_local_sweep.py`, `run_all_local.sh` | Several local CPU conditions back to back. Not the study path since 14 October 2026; kept for local reruns of pilots and smoke tests. `run_local_sweep.py` refuses to run before the freeze tag |
| `rerun_llama_pretokenizer_fix.sh` | Repeated every pre-freeze Llama-3-8B run after the pre-tokenizer fix of 1 October 2026 (Section 3.5) |
| `run_drybean_smoke.sh` | Pre-freeze smoke test of the Dry Bean prompt and parser; never scored in the study |
| `select_colab_smoke.py`, `make_colab_smoke_notebook.py` | The Colab smoke set and its notebook |
| `make_colab_runner_notebook.py`, `make_colab_vscode_notebook.py`, `make_colab_crosscheck_notebook.py`, `make_colab_bundle.py`, `import_colab_outputs.py` | Colab notebooks, the frozen bundle and the import of Colab outputs (Section 4) |
| `update_model_readme.py` | Regenerates `models/README.md` from the config, the build record and the files on disk |
| `build_pilot_report_shell.py`, `build_frozen_spec_shell.py`, `build_dissertation_shells.py` | Word shells for the Phase 1 and Phase 2 supervisor artefacts and the first chapter files |

## 8. Conventions

- Every parameter lives in `configs/`; nothing is hard-coded in a script. Each script opens with a docstring giving its usage and, where it implements a design decision, the decision and where it is recorded.
- Every log starts with a header record: dataset, model, precision, GGUF type, SHA-256 hashes of the model file, instance file, templates, parser rules and configuration, decoding and runtime parameters, and the environment (host, OS, CPU, RAM, GPU, Python and library versions, llama.cpp CPU features). A resumed run adds a resume record with the same environment block.
- Runs are resumable: a run skips the instance ids already in its log, and logs only grow.
- Superseded files are kept, never deleted, under names starting with `_superseded_` (for example the Llama-3-8B runs before the pre-tokenizer fix).
- Every number in Chapters 3 to 5 is generated by a script from a file in `outputs/`; no result is typed, estimated or interpolated.

## 9. Submission archive (thesis Appendix I)

The archive submitted with the thesis (`Submission/Experiment.zip`) is built from this folder by the scripts in `tools/experiment_submission/`, which give it its own README (`README_archive.md`). Model files are left out because of their size; their sources and hashes are listed in it. In the archive, `make_draft_figures.py` is named `make_genuine_set_figure.py`, as in Table I.2.
