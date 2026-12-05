# Dataset checksums

Recorded by `scripts/prepare_data.py` on 27 August 2026 (full detail in `data/processed/<dataset>/manifest.json`). Both datasets are CC BY 4.0 and are the two approved in the topic submission; any new dataset must be checked against `Topic Submission/Dataset Links _ Rejections.xlsx` first.

## Raw files (as downloaded from the UCI static URLs)

| Dataset | File | SHA-256 | Bytes | Rows | Columns |
|---|---|---|---|---|---|
| UCI 468 Online Shoppers Purchasing Intention | online_shoppers_purchasing_intention_dataset.zip | 2972e6184d3ad7beaaa831d9fc2b059dc3ee29df69d1ec593c466a5cd8485d14 | 1,072,219 | | |
| UCI 468 (extracted) | online_shoppers_intention.csv | b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9 | 1,072,063 | 12,330 | 17 features plus Revenue |
| UCI 602 Dry Bean | dry_bean_dataset.zip | 0a64eff5be87f48c3dbbfc0a12a56c5d5b5167ef8e61cd45d69b3e7c7130c06f | 4,738,776 | | |
| UCI 602 (extracted) | Dry_Bean_Dataset.xlsx | a9efa69741c6c5d95167c962a13da23a456f7e940402a5add12639790e01f714 | 3,043,341 | 13,611 | 16 features plus Class |

Shape and class-rate checks passed against `configs/experiment.yaml` (Online Shoppers positive rate 1,908 of 12,330 = 15.47 percent; Dry Bean 7 classes).

## Stratified splits (seed 42, 70/15/15, `data/processed/`)

| Dataset | Split | Rows | Class distribution |
|---|---|---|---|
| Online Shoppers | train | 8,630 | False 7,295; True 1,335 |
| Online Shoppers | validation | 1,850 | False 1,563; True 287 |
| Online Shoppers | test | 1,850 | False 1,564; True 286 |
| Dry Bean | train | 9,527 | BARBUNYA 925; BOMBAY 365; CALI 1,141; DERMASON 2,482; HOROZ 1,350; SEKER 1,419; SIRA 1,845 |
| Dry Bean | validation | 2,042 | BARBUNYA 198; BOMBAY 79; CALI 244; DERMASON 532; HOROZ 289; SEKER 304; SIRA 396 |
| Dry Bean | test | 2,042 | BARBUNYA 199; BOMBAY 78; CALI 245; DERMASON 532; HOROZ 289; SEKER 304; SIRA 395 |

Each split keeps the original row position in column `row_id`. Parquet checksums are in the manifests.

## Capability anchor text (added 19 September 2026)

Not a study dataset: the fixed text scored by the capability anchor (WikiText-2 perplexity). Downloaded by `scripts/run_anchor.py` from the URL in `configs/experiment.yaml` (Salesforce/wikitext on Hugging Face, wikitext-2-raw-v1 test split, Creative Commons Attribution-ShareAlike). The same file is scored at every precision; the anchor records repeat this hash.

| File | SHA-256 | Bytes |
|---|---|---|
| wikitext-2-raw-v1_test.parquet | 5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91 | 732,610 |
