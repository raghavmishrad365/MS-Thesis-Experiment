"""Dataset download, checksum recording, loading and stratified splitting.

Parameters in configs/experiment.yaml (seed, split fractions, expected shapes). The two
datasets are UCI 468 Online Shoppers Purchasing Intention and UCI 602 Dry Bean.

Processed splits keep the raw column values (no encoding). Feature encoding is a
classifier decision and lives in classifier.py so that the split files stay neutral.
"""
from __future__ import annotations

import hashlib
import io
import json
import platform
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

EXPERIMENTS_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = EXPERIMENTS_DIR / "data" / "raw"
PROCESSED_DIR = EXPERIMENTS_DIR / "data" / "processed"
CONFIG_PATH = EXPERIMENTS_DIR / "configs" / "experiment.yaml"

# Run records: outputs/ inside this folder if it exists, otherwise beside it (the layout of the
# submitted archive: <archive>/code and <archive>/outputs). Paths in the configs that start with
# outputs/ resolve to OUTPUTS_DIR.
OUTPUTS_DIR = (EXPERIMENTS_DIR.parent / "outputs"
               if not (EXPERIMENTS_DIR / "outputs").exists() and (EXPERIMENTS_DIR.parent / "outputs").exists()
               else EXPERIMENTS_DIR / "outputs")


def project_path(rel: str | Path) -> Path:
    """Resolve a project-relative path from the configs or the command line (outputs/... goes to OUTPUTS_DIR)."""
    rel = Path(rel)
    if not rel.is_absolute() and rel.parts[:1] == ("outputs",):
        return OUTPUTS_DIR.joinpath(*rel.parts[1:])
    return EXPERIMENTS_DIR / rel


def project_rel(path: str | Path) -> str:
    """Inverse of project_path, for messages and bundle member names: outputs/... or a path under the code folder."""
    path = Path(path).resolve()
    try:
        return "outputs/" + path.relative_to(OUTPUTS_DIR.resolve()).as_posix()
    except ValueError:
        return path.relative_to(EXPERIMENTS_DIR).as_posix()

UCI_STATIC = "https://archive.ics.uci.edu/static/public/{uci_id}/{slug}.zip"

DATASETS = {
    "online_shoppers": {
        "slug": "online+shoppers+purchasing+intention+dataset",
        "zip_name": "online_shoppers_purchasing_intention_dataset.zip",
        "member_suffix": "online_shoppers_intention.csv",
    },
    "dry_bean": {
        "slug": "dry+bean+dataset",
        "zip_name": "dry_bean_dataset.zip",
        "member_suffix": "Dry_Bean_Dataset.xlsx",
    },
}


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download_zip(name: str, cfg: dict, raw_dir: Path = RAW_DIR, force: bool = False) -> Path:
    """Download the UCI zip for a dataset if it is not already present."""
    meta = DATASETS[name]
    dest = raw_dir / meta["zip_name"]
    if dest.exists() and not force:
        return dest
    url = UCI_STATIC.format(uci_id=cfg["datasets"][name]["uci_id"], slug=meta["slug"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as resp, open(dest, "wb") as out:
        out.write(resp.read())
    return dest


def extract_member(name: str, raw_dir: Path = RAW_DIR) -> Path:
    """Extract the single data file from the zip into data/raw and return its path."""
    meta = DATASETS[name]
    zip_path = raw_dir / meta["zip_name"]
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if m.endswith(meta["member_suffix"])]
        if len(members) != 1:
            raise FileNotFoundError(f"expected one member ending {meta['member_suffix']} in {zip_path}, found {members}")
        target = raw_dir / Path(members[0]).name
        if not target.exists():
            with zf.open(members[0]) as src, open(target, "wb") as dst:
                dst.write(src.read())
    return target


def load_raw(name: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    path = extract_member(name, raw_dir)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    if path.suffix == ".xlsx":
        return pd.read_excel(path)
    raise ValueError(f"unsupported raw file {path}")


def validate_shape(name: str, df: pd.DataFrame, cfg: dict) -> None:
    dcfg = cfg["datasets"][name]
    target = dcfg["target"]
    if target not in df.columns:
        raise ValueError(f"{name}: target column {target} missing; columns are {list(df.columns)}")
    n_rows, n_cols = df.shape
    n_features = n_cols - 1
    if n_rows != dcfg["expected_rows"]:
        raise ValueError(f"{name}: expected {dcfg['expected_rows']} rows, found {n_rows}")
    if n_features != dcfg["expected_features"]:
        raise ValueError(f"{name}: expected {dcfg['expected_features']} features, found {n_features}")
    if "expected_classes" in dcfg and df[target].nunique() != dcfg["expected_classes"]:
        raise ValueError(f"{name}: expected {dcfg['expected_classes']} classes, found {df[target].nunique()}")
    if "expected_positive_rate" in dcfg:
        rate = float(df[target].astype(bool).mean())
        if abs(rate - dcfg["expected_positive_rate"]) > 0.001:
            raise ValueError(f"{name}: expected positive rate {dcfg['expected_positive_rate']}, found {rate:.4f}")


@dataclass
class Splits:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    def as_dict(self) -> dict[str, pd.DataFrame]:
        return {"train": self.train, "validation": self.validation, "test": self.test}


def stratified_split(df: pd.DataFrame, target: str, fractions: dict, seed: int) -> Splits:
    """Two-stage stratified split into train, validation and test with a fixed seed.

    Row order is first fixed by a stable index so the split is reproducible regardless
    of how the raw file was read. The original row position is kept in column row_id.
    """
    if abs(fractions["train"] + fractions["validation"] + fractions["test"] - 1.0) > 1e-9:
        raise ValueError("split fractions must sum to 1")
    frame = df.copy()
    frame.insert(0, "row_id", range(len(frame)))
    # Integer sizes avoid floating-point drift (1 - 0.7 is 0.30000000000000004, which sklearn
    # would ceil to one extra held-out row).
    n = len(frame)
    n_test = round(n * fractions["test"])
    n_validation = round(n * fractions["validation"])
    train, rest = train_test_split(
        frame, test_size=n_test + n_validation, stratify=frame[target], random_state=seed
    )
    validation, test = train_test_split(
        rest, test_size=n_test, stratify=rest[target], random_state=seed
    )
    return Splits(train.reset_index(drop=True), validation.reset_index(drop=True), test.reset_index(drop=True))


def class_distribution(df: pd.DataFrame, target: str) -> dict:
    counts = df[target].value_counts().sort_index()
    return {str(k): int(v) for k, v in counts.items()}


def prepare_dataset(name: str, cfg: dict | None = None, raw_dir: Path = RAW_DIR, processed_dir: Path = PROCESSED_DIR) -> dict:
    """Download, verify, split and save one dataset. Returns the manifest that was written."""
    cfg = cfg or load_config()
    dcfg = cfg["datasets"][name]
    zip_path = download_zip(name, cfg, raw_dir)
    data_path = extract_member(name, raw_dir)
    df = load_raw(name, raw_dir)
    validate_shape(name, df, cfg)

    splits = stratified_split(df, dcfg["target"], dcfg["split"], cfg["seed"])
    out_dir = processed_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for split_name, frame in splits.as_dict().items():
        path = out_dir / f"{split_name}.parquet"
        frame.to_parquet(path, index=False)
        files[split_name] = {
            "file": path.name,
            "rows": int(len(frame)),
            "class_distribution": class_distribution(frame, dcfg["target"]),
            "sha256": sha256_file(path),
        }

    manifest = {
        "dataset": name,
        "uci_id": dcfg["uci_id"],
        "source_url": dcfg["url"],
        "doi": dcfg["doi"],
        "raw_zip": {"file": zip_path.name, "sha256": sha256_file(zip_path), "bytes": zip_path.stat().st_size},
        "raw_data_file": {"file": data_path.name, "sha256": sha256_file(data_path), "bytes": data_path.stat().st_size},
        "rows": int(len(df)),
        "features": int(df.shape[1] - 1),
        "columns": list(df.columns),
        "target": dcfg["target"],
        "class_distribution": class_distribution(df, dcfg["target"]),
        "seed": cfg["seed"],
        "split_fractions": dcfg["split"],
        "splits": files,
        "environment": {"python": platform.python_version(), "pandas": pd.__version__},
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def load_split(name: str, split: str, processed_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    return pd.read_parquet(processed_dir / name / f"{split}.parquet")


def load_manifest(name: str, processed_dir: Path = PROCESSED_DIR) -> dict:
    with open(processed_dir / name / "manifest.json", "r", encoding="utf-8") as fh:
        return json.load(fh)
