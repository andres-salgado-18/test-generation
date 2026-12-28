"""Batch inference with vLLM: N sampled generations per record, resumable.

Meant to live in src/ of the project repo and be run from the repo root:

    python src/run_inference_vllm.py              # full run (resumes if interrupted)
    LIMIT=50 python src/run_inference_vllm.py     # quick test

Setup relative to exp-setup/run.py -> generate_text():
  - same input format: model chat template, single user turn, no system prompt passed
    (note: the Qwen template adds its own default system prompt, in both pipelines)
  - N_GENERATIONS sampled responses per prompt (run.py draws one)
  - sampling parameters and max_tokens are explicit design choices (see constants below);
    run.py uses max_new_tokens=200 and the TransformerLens sampling defaults.

Input : DATASET = JSON list of dicts, each with a non-empty "prompt" string.
Output: OUT (default output/generations_qwen72b_vllm.jsonl), one JSON per line =
        original record + {"row_index", "generations": [{"text", "tokens", "finish"}]}
        and OUT with a .config.json suffix, holding the run configuration, versions,
        hardware, dataset md5 and git commit.

Resuming: records already present in OUT (by row_index) are skipped. The run aborts if
the generation settings or the dataset differ from the ones recorded in the config file.
Delete OUT and its .config.json to start over with new settings.

Env vars: DATASET, OUT, MODEL, TP (default 2), MAX_TOKENS (default 500), LIMIT.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version

MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-72B-Instruct")
IN_PATH = os.environ.get("DATASET", "dataset/sensitivity_dataset.json")
OUT_PATH = os.environ.get("OUT", "output/generations_qwen72b_vllm.jsonl")
CONFIG_PATH = os.path.splitext(OUT_PATH)[0] + ".config.json"

N_GENERATIONS = 5
CHUNK = 500  # records per chunk; each chunk is flushed to disk
TP = int(os.environ.get("TP", 2))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", 1024))
# Sampling = recommended by the Qwen2.5-Instruct authors.

TEMPERATURE, TOP_P, TOP_K, REPETITION_PENALTY = 0.7, 0.8, 20, 1.05
SEED = 0
MAX_MODEL_LEN = 8192

# Settings that must be identical across runs that write to the same OUT file.
MUST_MATCH = [
    "model", "model_revision", "dtype", "tensor_parallel_size", "n_generations",
    "temperature", "top_p", "top_k", "repetition_penalty", "max_tokens", "seed", "max_model_len", "dataset_md5",
]
# Differences here only produce a warning.
WARN_IF_DIFFERENT = ["vllm", "torch", "gpu", "git_commit"]


def run(cmd):
    """Run a command and return its stripped stdout, or None on any failure."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def model_revision():
    """Commit hash of the locally cached model snapshot (None if not cached)."""
    try:
        from huggingface_hub import snapshot_download

        return os.path.basename(snapshot_download(MODEL, local_files_only=True))
    except Exception:
        return None


def load_records(path):
    with open(path) as f:
        records = json.load(f)
    if not isinstance(records, list):
        sys.exit(f"{path}: expected a JSON list of records")
    bad = [
        i for i, r in enumerate(records)
        if not isinstance(r, dict) or not isinstance(r.get("prompt"), str) or not r["prompt"].strip()
    ]
    if bad:
        sys.exit(f"{len(bad)} records without a valid 'prompt' (first indices: {bad[:5]})")
    return records


def load_done(path):
    """Return the set of row_index already written. Drops an incomplete last line."""
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        lines = f.read().splitlines()
    done, valid = set(), []
    for n, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            done.add(json.loads(line)["row_index"])
            valid.append(line)
        except (json.JSONDecodeError, KeyError):
            if n == len(lines) - 1:
                print(f"Dropping incomplete last line of {path}")
                continue
            sys.exit(f"{path}: corrupt line {n + 1}; fix or delete the file")
    tmp = path + ".tmp"
    with open(tmp, "w") as f:  # rewrite clean (also guarantees a trailing newline)
        f.writelines(line + "\n" for line in valid)
    os.replace(tmp, path)
    return done


def build_config(dataset_md5, n_records):
    gpu = run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
    return {
        "model": MODEL,
        "model_revision": model_revision(),
        "dtype": "bfloat16",
        "tensor_parallel_size": TP,
        "n_generations": N_GENERATIONS,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "top_k": TOP_K,
        "repetition_penalty": REPETITION_PENALTY,
        "max_tokens": MAX_TOKENS,
        "seed": SEED,
        "max_model_len": MAX_MODEL_LEN,
        "dataset": IN_PATH,
        "dataset_md5": dataset_md5,
        "n_records": n_records,
        "gpu": gpu.splitlines() if gpu else None,
        "git_commit": run(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(run(["git", "status", "--porcelain"])),
        "vllm": version("vllm"),
        "torch": version("torch"),
        "python": platform.python_version(),
    }


def check_resume(config, done):
    """Abort if resuming with different settings. Return the list of previous runs."""
    if not done or not os.path.exists(CONFIG_PATH):
        return []
    with open(CONFIG_PATH) as f:
        prev = json.load(f)
    diffs = {k: (prev.get(k), config[k]) for k in MUST_MATCH if prev.get(k) != config[k]}
    if diffs:
        sys.exit(
            "Existing output was generated with different settings (old, new):\n"
            + json.dumps(diffs, indent=2)
            + f"\nDelete {OUT_PATH} and {CONFIG_PATH} to start over."
        )
    for k in WARN_IF_DIFFERENT:
        if prev.get(k) != config[k]:
            print(f"WARNING: {k} differs from the previous run: {prev.get(k)} -> {config[k]}")
    return prev.get("runs", [])


def main():
    from vllm import LLM, SamplingParams

    os.makedirs(os.path.dirname(OUT_PATH) or ".", exist_ok=True)

    records = load_records(IN_PATH)
    with open(IN_PATH, "rb") as f:
        dataset_md5 = hashlib.md5(f.read()).hexdigest()
    print(f"Loaded {len(records)} records from {IN_PATH} (md5 {dataset_md5})")

    done = load_done(OUT_PATH)
    todo = [(i, r) for i, r in enumerate(records) if i not in done]
    limit = os.environ.get("LIMIT")
    if limit:
        todo = todo[: int(limit)]
    print(f"{len(done)} already done, {len(todo)} to go")

    # Record the run configuration (for reproducibility / the paper)
    config = build_config(dataset_md5, len(records))
    runs = check_resume(config, done)
    config["runs"] = runs + [{"timestamp_utc": datetime.now(timezone.utc).isoformat(), "limit": limit}]
    with open(CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2)

    llm = LLM(
        MODEL,
        dtype="bfloat16",
        tensor_parallel_size=TP,
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=0.92,
        seed=SEED,
    )
    params = SamplingParams(
        n=N_GENERATIONS,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        top_k=TOP_K,
        repetition_penalty=REPETITION_PENALTY,
        max_tokens=MAX_TOKENS,
    )

    for start in range(0, len(todo), CHUNK):
        batch = todo[start : start + CHUNK]
        outs = llm.chat([[{"role": "user", "content": r["prompt"]}] for _, r in batch], params)
        with open(OUT_PATH, "a") as f:
            for (i, r), o in zip(batch, outs):
                rec = dict(r)
                rec["row_index"] = i
                rec["generations"] = [
                    {"text": c.text, "tokens": len(c.token_ids), "finish": c.finish_reason}
                    for c in o.outputs
                ]
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        print(f"chunk {start // CHUNK + 1} done ({min(start + CHUNK, len(todo))}/{len(todo)})", flush=True)


if __name__ == "__main__":
    main()
