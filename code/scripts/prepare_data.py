"""Download, verify, split and save both datasets.

Usage (from code/):  uv run python scripts/prepare_data.py

Writes data/processed/<dataset>/{train,validation,test}.parquet and manifest.json,
and prints the checksum lines to paste into data/CHECKSUMS.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis.data import load_config, prepare_dataset  # noqa: E402


def main() -> None:
    cfg = load_config()
    for name in ("online_shoppers", "dry_bean"):
        m = prepare_dataset(name, cfg)
        print(f"\n[{name}] UCI {m['uci_id']}  rows={m['rows']}  features={m['features']}  target={m['target']}")
        print(f"  raw zip  : {m['raw_zip']['file']}  sha256={m['raw_zip']['sha256']}  bytes={m['raw_zip']['bytes']}")
        print(f"  raw data : {m['raw_data_file']['file']}  sha256={m['raw_data_file']['sha256']}  bytes={m['raw_data_file']['bytes']}")
        print(f"  classes  : {m['class_distribution']}")
        for split, info in m["splits"].items():
            print(f"  {split:10s} rows={info['rows']:5d}  classes={info['class_distribution']}")


if __name__ == "__main__":
    main()
