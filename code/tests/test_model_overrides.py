"""The Llama 3 pre-tokenizer override (configs/experiment.yaml models.llama3_8b.kv_overrides, 1 Oct 2026)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis.data import load_config  # noqa: E402
from thesis.generation import kv_overrides_for  # noqa: E402


def test_llama_pre_tokenizer_override_present():
    cfg = load_config()
    assert kv_overrides_for(cfg, "llama3_8b") == {"tokenizer.ggml.pre": "llama-bpe"}


def test_phi_has_no_override():
    assert kv_overrides_for(load_config(), "phi3_mini") is None
