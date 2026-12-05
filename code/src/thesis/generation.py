"""Generation runner: one condition, one prompt kind, resumable JSONL log, format check and one retry.

Shared decoding configuration read by the Colab and local pipelines; identical GGUF files; regex
format check immediately after generation, one automatic regeneration, second failure logged
with the raw text and excluded from the four faithfulness metrics. Every parameter is read from
configs/experiment.yaml; the same module runs locally (CPU) and on Colab (CUDA build).

Retry mode (set on 19 September 2026, confirmed on 1 October 2026): with greedy decoding a verbatim
regeneration would reproduce the failed text, so the default retry mode format_reminder_turn
sends the same prompt again as a second conversational turn: the failed answer followed by a
fixed reminder of the format rules (configs/prompts/retry_v0.1.txt). The alternative mode
resample regenerates the original prompt with a different seed (only meaningful when the
decoding temperature is above zero).

Log layout (outputs/logs/<dataset>__<model>__<precision>__<instances>__<kind>.jsonl):
- first record type=header: run identity, config and template hashes, model file hash,
  decoding and runtime parameters, environment record;
- one record type=instance per instance: prompt, every attempt with raw text and timings,
  the parse of the final attempt and the format outcome;
- a record type=resume with a fresh environment record whenever a run is continued.
"""
from __future__ import annotations

import gc
import hashlib
import json
import time
import uuid
from pathlib import Path

import pandas as pd

from thesis.data import EXPERIMENTS_DIR, load_config, load_split, sha256_file, OUTPUTS_DIR, project_path
from thesis.environment import environment_record
from thesis.instances import load_instances
from thesis.parser import LabelParser, NarrativeParser, load_rules
from thesis.prompts import PromptBuilder
from thesis.reference import load_reference

LOGS_DIR = OUTPUTS_DIR / "logs"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def kv_overrides_for(cfg: dict, model_key: str) -> dict | None:
    """GGUF metadata overrides applied at load time (configs/experiment.yaml models.<key>.kv_overrides)."""
    ov = cfg["models"][model_key].get("kv_overrides")
    return dict(ov) if ov else None


def model_file_for(cfg: dict, model_key: str, precision: str, models_dir: Path | None = None) -> Path | None:
    """GGUF file of a build; None for the cross-check precisions BNB8, BNB4 and HF16, which load Hugging Face weights."""
    if precision.startswith(("BNB", "HF")):
        return None
    mcfg = cfg["models"][model_key]
    models_dir = models_dir or EXPERIMENTS_DIR / "models"
    return models_dir / mcfg["dir"] / mcfg["builds"][precision]


def log_path_for(dataset: str, model_key: str, precision: str, instances_name: str, kind: str, logs_dir: Path = LOGS_DIR) -> Path:
    inst = Path(instances_name).stem.replace("instances_", "") if instances_name.endswith(".json") else instances_name
    return logs_dir / f"{dataset}__{model_key}__{precision}__{inst}__{kind}.jsonl"


def features_for(dataset: str) -> list[str]:
    if dataset == "online_shoppers":
        from thesis.classifier import ONLINE_SHOPPERS_FEATURES

        return list(ONLINE_SHOPPERS_FEATURES)
    if dataset == "dry_bean":
        from thesis.classifier import DRY_BEAN_FEATURES

        return list(DRY_BEAN_FEATURES)
    raise ValueError(dataset)


class Engine:
    """Thin wrapper over llama_cpp.Llama with the shared decoding configuration."""

    def __init__(self, model_path: Path, cfg: dict, n_threads: int, n_gpu_layers: int, verbose: bool = False,
                 kv_overrides: dict | None = None):
        import llama_cpp

        d = cfg["generation"]["decoding"]
        r = cfg["generation"]["runtime"]
        t0 = time.time()
        self.llm = llama_cpp.Llama(
            model_path=str(model_path), n_ctx=int(d["context_window"]), n_threads=int(n_threads),
            n_threads_batch=int(n_threads), n_gpu_layers=int(n_gpu_layers), n_batch=int(r.get("n_batch", 512)),
            seed=int(d["seed"]), verbose=verbose, kv_overrides=kv_overrides,
        )
        self.kv_overrides = kv_overrides
        self.load_seconds = round(time.time() - t0, 1)
        self.decoding = dict(d)
        self.n_threads = int(n_threads)
        self.n_gpu_layers = int(n_gpu_layers)
        self.chat_format = getattr(self.llm, "chat_format", None)
        meta = dict(self.llm.metadata) if hasattr(self.llm, "metadata") else {}
        self.model_meta = {k: meta[k] for k in ("general.architecture", "general.file_type", "general.name") if k in meta}
        self.chat_template_in_gguf = "tokenizer.chat_template" in meta

    def generate(self, messages: list[dict], seed: int | None = None, max_tokens: int | None = None) -> dict:
        """max_tokens overrides the shared value for one prompt kind (label answers, config label_max_tokens)."""
        d = self.decoding
        t0 = time.time()
        out = self.llm.create_chat_completion(
            messages=messages,
            temperature=float(d["temperature"]), top_p=float(d["top_p"]), top_k=int(d["top_k"]),
            min_p=0.0, typical_p=1.0, repeat_penalty=float(d["repeat_penalty"]),
            max_tokens=int(max_tokens if max_tokens is not None else d["max_tokens"]), seed=int(seed if seed is not None else d["seed"]),
        )
        seconds = time.time() - t0
        usage = out.get("usage", {})
        choice = out["choices"][0]
        return {
            "raw_text": choice["message"]["content"],
            "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "seconds": round(seconds, 2),
        }

    def close(self) -> None:
        del self.llm
        gc.collect()


class ConditionRun:
    def __init__(self, dataset: str, model_key: str, precision: str, instances_name: str, kind: str, site: str,
                 cfg: dict | None = None, n_threads: int | None = None, n_gpu_layers: int | None = None,
                 models_dir: Path | None = None, logs_dir: Path = LOGS_DIR):
        assert kind in ("explanation", "label")
        self.cfg = cfg or load_config()
        self.dataset, self.model_key, self.precision, self.kind, self.site = dataset, model_key, precision, kind, site
        self.instances = load_instances(dataset, instances_name)
        self.instances_name = instances_name
        self.features = features_for(dataset)
        self.refs = load_reference(dataset)
        test = load_split(dataset, "test")
        self.rows = test.set_index("row_id")
        self.builder = PromptBuilder(dataset, self.cfg, self.features)
        self.rules = load_rules()
        self.parser = NarrativeParser(dataset, self.features, self.rules)
        self.label_parser = LabelParser(self.builder.label_options, self.rules)
        rt = self.cfg["generation"]["runtime"]
        self.n_threads = int(n_threads if n_threads is not None else rt["n_threads_local"])
        self.n_gpu_layers = int(n_gpu_layers if n_gpu_layers is not None else rt["n_gpu_layers_local"])
        self.toolchain = "bitsandbytes" if precision.startswith("BNB") else "transformers" if precision.startswith("HF") else "llama.cpp"
        self.model_path = model_file_for(self.cfg, model_key, precision, models_dir)
        self.log_path = log_path_for(dataset, model_key, precision, instances_name, kind, logs_dir)
        self.retry_mode = self.cfg["generation"]["retry"].get("mode", "format_reminder_turn")
        self.max_retries = int(self.cfg["generation"]["retry"]["max_retries"])
        lm = self.cfg["generation"].get("label_max_tokens")
        self.kind_max_tokens = int(lm) if (kind == "label" and lm is not None) else None
        self.engine: Engine | None = None

    # ---- log helpers --------------------------------------------------------------------
    def done_ids(self) -> set[int]:
        if not self.log_path.exists():
            return set()
        done = set()
        with open(self.log_path, "r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("type") == "instance":
                    done.add(int(rec["row_id"]))
        return done

    def _append(self, rec: dict) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def header(self, run_id: str) -> dict:
        g = self.cfg["generation"]
        templates = {k: {"file": v, "sha256": sha256_file(EXPERIMENTS_DIR / v)} for k, v in self.builder.template_files.items()}
        inst_file = project_path(self.instances_name) if self.instances_name.endswith(".json") else \
            EXPERIMENTS_DIR / "data" / "processed" / self.dataset / f"instances_{self.instances_name}.json"
        return {
            "type": "header", "run_id": run_id, "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "dataset": self.dataset, "model": self.model_key, "precision": self.precision,
            "gguf_type": self.cfg["precision_map"].get(self.precision, "transformers_float16"), "prompt_kind": self.kind, "site": self.site,
            "instances": {"name": self.instances["name"], "n": self.instances["n"], "file": inst_file.name, "sha256": sha256_file(inst_file)},
            "toolchain": self.toolchain,
            "model_file": ({"name": self.model_path.name, "bytes": self.model_path.stat().st_size, "sha256": sha256_file(self.model_path)}
                           if self.model_path else {"name": self.cfg["cross_check"]["hf_repo"], "bytes": None, "sha256": None,
                                                    "hf_revision": getattr(self.engine, "revision", None)}),
            "templates": templates,
            "parser_rules": {"file": "configs/parser_rules.yaml", "version": self.rules["version"], "sha256": sha256_file(EXPERIMENTS_DIR / "configs" / "parser_rules.yaml")},
            "config_sha256": sha256_file(EXPERIMENTS_DIR / "configs" / "experiment.yaml"),
            "decoding": dict(g["decoding"]), "max_tokens_this_kind": self.kind_max_tokens or int(g["decoding"]["max_tokens"]),
            "n_drivers_requested": g["n_drivers_requested"],
            "retry": {"max_retries": self.max_retries, "mode": self.retry_mode, "on_second_failure": g["retry"]["on_second_failure"]},
            "runtime": {"n_threads": self.n_threads, "n_gpu_layers": self.n_gpu_layers, "n_batch": g["runtime"].get("n_batch", 512)},
            "engine": {"load_seconds": self.engine.load_seconds, "chat_format": self.engine.chat_format,
                       "kv_overrides": self.engine.kv_overrides,
                       "chat_template_in_gguf": self.engine.chat_template_in_gguf, "model_meta": self.engine.model_meta},
            "environment": environment_record(self.site),
        }

    # ---- one instance -------------------------------------------------------------------
    def check(self, text: str) -> tuple[bool, dict]:
        if self.kind == "explanation":
            parsed = self.parser.parse(text)
            return parsed.format_ok, parsed.as_dict()
        res = self.label_parser.parse(text)
        return res["format_ok"], res

    def run_instance(self, row_id: int) -> dict:
        row = self.rows.loc[row_id]
        ref = self.refs[row_id]
        if self.kind == "explanation":
            prompt = self.builder.explanation(row, ref["predicted_label_name"])
            retry_text = self.builder.retry(row)
        else:
            prompt = self.builder.label(row)
            retry_text = self.builder.label_retry(row)
        messages = [{"role": "user", "content": prompt}]
        attempts = []
        started = time.strftime("%Y-%m-%d %H:%M:%S")
        final_ok = False
        final_parse = None
        for attempt in range(1, self.max_retries + 2):
            seed = None
            if attempt > 1 and self.retry_mode == "resample":
                seed = int(self.cfg["generation"]["decoding"]["seed"]) + attempt
                msgs = messages
            elif attempt > 1:
                msgs = messages + [{"role": "assistant", "content": attempts[-1]["raw_text"]}, {"role": "user", "content": retry_text}]
            else:
                msgs = messages
            gen = self.engine.generate(msgs, seed=seed, max_tokens=self.kind_max_tokens)
            ok, parse = self.check(gen["raw_text"])
            attempts.append({"attempt": attempt, "retry_mode": (self.retry_mode if attempt > 1 else None), "seed": seed,
                             **gen, "format_ok": ok, "parse": parse})
            final_ok, final_parse = ok, parse
            if ok:
                break
        rec = {
            "type": "instance", "row_id": int(row_id), "dataset": self.dataset, "model": self.model_key,
            "precision": self.precision, "prompt_kind": self.kind,
            "true_label_name": ref["true_label_name"], "predicted_label_name": ref["predicted_label_name"],
            "prompt": prompt, "prompt_sha256": sha256_text(prompt), "retry_prompt": retry_text if len(attempts) > 1 else None,
            "attempts": attempts, "n_attempts": len(attempts), "format_failed": not final_ok,
            "final_text": attempts[-1]["raw_text"], "parsed": final_parse,
            "started_at": started, "ended_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        if self.kind == "label":
            rec["label_matches"] = (final_parse["label"] == ref["predicted_label_name"]) if final_ok else None
        return rec

    # ---- the run ------------------------------------------------------------------------
    def run(self, limit: int | None = None, verbose: bool = True, max_new: int | None = None) -> dict:
        """limit: only the first limit instances of the set; max_new: at most max_new not yet done (chunked Colab sessions)."""
        ids = [int(x) for x in self.instances["row_ids"]]
        if limit:
            ids = ids[:limit]
        done = self.done_ids()
        todo = [i for i in ids if i not in done]
        if max_new:
            todo = todo[:max_new]
        if verbose:
            print(f"{self.log_path.name}: {len(done)} done, {len(todo)} to do", flush=True)
        if not todo:
            return {"done": len(done), "total": len(ids), "generated": 0, "log": str(self.log_path)}
        if self.toolchain in ("bitsandbytes", "transformers"):
            from thesis.hf_engine import HFEngine

            self.engine = HFEngine(self.cfg, self.model_key, self.precision)
        else:
            self.engine = Engine(self.model_path, self.cfg, self.n_threads, self.n_gpu_layers,
                                 kv_overrides=kv_overrides_for(self.cfg, self.model_key))
        run_id = uuid.uuid4().hex[:12]
        if self.log_path.exists() and done:
            self._append({"type": "resume", "run_id": run_id, "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                          "already_done": len(done), "environment": environment_record(self.site),
                          "model_file_sha256": sha256_file(self.model_path) if self.model_path else None,
                          "hf_revision": getattr(self.engine, "revision", None),
                          "engine": {"load_seconds": self.engine.load_seconds}})
        elif not self.log_path.exists():
            self._append(self.header(run_id))
        n_fail = 0
        n_retry = 0
        t_start = time.time()
        for k, row_id in enumerate(todo, 1):
            rec = self.run_instance(row_id)
            rec["run_id"] = run_id
            self._append(rec)
            n_fail += int(rec["format_failed"])
            n_retry += int(rec["n_attempts"] > 1)
            if verbose:
                a = rec["attempts"][-1]
                elapsed = time.time() - t_start
                eta = elapsed / k * (len(todo) - k)
                print(f"  [{k}/{len(todo)}] row {row_id}: {a['completion_tokens']} tok in {a['seconds']} s, "
                      f"attempts {rec['n_attempts']}, format {'FAIL' if rec['format_failed'] else 'ok'}; "
                      f"retries {n_retry}, failures {n_fail}; eta {eta/60:.0f} min", flush=True)
        self.engine.close()
        return {"done": len(done) + len(todo), "total": len(ids), "generated": len(todo), "retries": n_retry, "failures": n_fail,
                "seconds": round(time.time() - t_start, 1), "log": str(self.log_path)}


def read_log(path: Path) -> tuple[dict | None, list[dict], list[dict]]:
    """Return (header, instance records, resume records) of a log file."""
    header = None
    instances = []
    resumes = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("type") == "header":
                header = rec
            elif rec.get("type") == "instance":
                instances.append(rec)
            elif rec.get("type") == "resume":
                resumes.append(rec)
    return header, instances, resumes


def instances_frame(records: list[dict]) -> pd.DataFrame:
    rows = []
    for r in records:
        a = r["attempts"][-1]
        rows.append({
            "row_id": r["row_id"], "predicted_label_name": r["predicted_label_name"], "true_label_name": r["true_label_name"],
            "n_attempts": r["n_attempts"], "format_failed": r["format_failed"], "completion_tokens": a["completion_tokens"],
            "prompt_tokens": a["prompt_tokens"], "seconds": a["seconds"], "finish_reason": a["finish_reason"],
        })
    return pd.DataFrame(rows)
