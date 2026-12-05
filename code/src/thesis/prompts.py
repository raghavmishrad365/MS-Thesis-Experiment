"""Prompt rendering from feature values and the predicted label (never the SHAP values).

The prompt contains only the instance's feature values and the classifier's predicted label;
fixed output format; template anchored to the conversational method of TalkToModel (Slack et
al., 2023). Templates live in
configs/prompts/, the dataset text blocks in configs/prompts/feature_descriptions.yaml, the
number of drivers requested in configs/experiment.yaml (generation.n_drivers_requested).

Feature values are rendered from the raw split file (not the encoded matrix), so Month is a
month name, VisitorType a word and Weekend True or False; numeric values keep up to four
significant decimals. Feature names are the exact column names.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from thesis.data import EXPERIMENTS_DIR


def load_text(rel_path: str) -> str:
    with open(EXPERIMENTS_DIR / rel_path, "r", encoding="utf-8") as fh:
        return fh.read().strip()


def load_descriptions(cfg: dict) -> dict:
    with open(EXPERIMENTS_DIR / cfg["generation"]["feature_descriptions"], "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def format_value(v) -> str:
    if isinstance(v, (bool,)) or str(type(v)).endswith("bool_'>"):
        return "True" if bool(v) else "False"
    if isinstance(v, (int,)) or str(type(v)).endswith("int64'>"):
        return str(int(v))
    if isinstance(v, float) or str(type(v)).endswith("float64'>"):
        f = float(v)
        if f.is_integer():
            return str(int(f))
        return f"{f:.4g}" if abs(f) < 1 else f"{f:.6g}"
    return str(v)


def feature_lines(row: pd.Series, features: list[str]) -> str:
    return "\n".join(f"- {f}: {format_value(row[f])}" for f in features)


def description_lines(desc: dict, features: list[str]) -> str:
    return "\n".join(f"- {f}: {desc['features'][f]}" for f in features)


class PromptBuilder:
    def __init__(self, dataset: str, cfg: dict, features: list[str]):
        self.dataset = dataset
        self.cfg = cfg
        self.features = features
        self.desc = load_descriptions(cfg)[dataset]
        g = cfg["generation"]
        self.explanation_template = load_text(g["prompt_template"])
        self.label_template = load_text(g["label_prompt_template"])
        self.retry_template = load_text(g.get("retry_template", "configs/prompts/retry_v0.1.txt"))
        self.label_retry_template = load_text(g.get("label_retry_template", "configs/prompts/label_retry_v0.1.txt"))
        self.n_drivers = int(g["n_drivers_requested"])
        self.label_options_text = ", ".join(f'"{o}"' for o in self.desc["label_options"])

    def _common(self, row: pd.Series) -> dict:
        return {
            "task": self.desc["task"],
            "unit": self.desc["unit"],
            "feature_descriptions": description_lines(self.desc, self.features),
            "feature_values": feature_lines(row, self.features),
            "n_drivers": self.n_drivers,
            "direction_frame": self.desc["direction_frame"],
            "label_question": self.desc["label_question"],
            "label_options": self.label_options_text,
        }

    def explanation(self, row: pd.Series, predicted_label_name: str) -> str:
        return self.explanation_template.format(**self._common(row), predicted_label=predicted_label_name)

    def label(self, row: pd.Series) -> str:
        return self.label_template.format(**self._common(row))

    def retry(self, row: pd.Series) -> str:
        return self.retry_template.format(**self._common(row))

    def label_retry(self, row: pd.Series) -> str:
        return self.label_retry_template.format(**self._common(row))

    @property
    def label_options(self) -> list[str]:
        return list(self.desc["label_options"])

    @property
    def template_files(self) -> dict:
        g = self.cfg["generation"]
        return {
            "explanation": g["prompt_template"],
            "label": g["label_prompt_template"],
            "retry": g.get("retry_template", "configs/prompts/retry_v0.1.txt"),
            "label_retry": g.get("label_retry_template", "configs/prompts/label_retry_v0.1.txt"),
            "feature_descriptions": g["feature_descriptions"],
        }
