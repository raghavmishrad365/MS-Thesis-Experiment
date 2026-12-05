"""The bitsandbytes cross-check path (thesis.hf_engine, ConditionRun with BNB8 or BNB4); no model is loaded."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis.data import load_config  # noqa: E402
from thesis.generation import ConditionRun, log_path_for, model_file_for  # noqa: E402


def test_bnb_precisions_have_no_gguf_file():
    cfg = load_config()
    assert model_file_for(cfg, "phi3_mini", "BNB8") is None
    assert model_file_for(cfg, "phi3_mini", "INT8").name.endswith("Q8_0.gguf")


def test_crosscheck_config_pinned():
    cc = load_config()["cross_check"]
    assert cc["model"] == "phi3_mini" and len(cc["hf_revision"]) == 40
    assert cc["bnb_4bit_quant_type"] in ("nf4", "fp4")


def test_condition_run_bnb_setup():
    run = ConditionRun("online_shoppers", "phi3_mini", "BNB4", "crosscheck", "explanation", "colab")
    assert run.toolchain == "bitsandbytes" and run.model_path is None
    assert run.log_path == log_path_for("online_shoppers", "phi3_mini", "BNB4", "crosscheck", "explanation")
    assert len(run.instances["row_ids"]) == 200
