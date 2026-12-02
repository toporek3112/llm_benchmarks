"""Generate HumanEval+ solutions through an already-running completions endpoint.

Run from the llm_benchmarks repository root:
  python capability/scripts/humanevalplus_generate.py \
      --model google/gemma-2b \
      --output-dir capability/results/humanevalplus/gemma-2b \
      --concurrencies 8,32,64,128,256 \
      --repetitions 5

Outputs: <output-dir>/cN/run-R/<model-slug>/{generated_humanevalplus_<UTC>.jsonl,results_<UTC>.json}.
date.txt and time.txt are stored directly in run-R.
The campaign's run_windows.tsv lists completed generation windows, excluding grace and evaluation.

Each campaign requires a new output directory; there is no resume or overwrite.
Grids shuffle a fresh sorted concurrency list within each repetition (default: 5),
using --schedule-seed (default: 1234), separate from the fixed inference seed 0.
run_schedule.tsv and run_schedule.tsv.sha256 record the planned order before generation.
For one job, use --concurrencies 8 --repetitions 1.

--grace-seconds pauses between active runs; --dry-run prints the plan without data reads, file writes or server calls.

The server/tokenizer revision is configured separately when starting vLLM.
Only model inference happens here. This script NEVER executes generated code.
"""

import argparse
import csv
import gzip
import hashlib
import json
import random
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from importlib import import_module, metadata
from pathlib import Path
from time import perf_counter, sleep
from urllib.error import HTTPError, URLError

DATASET_MD5 = "fe585eb4df8c88d844eeb463ea4d0302"
DATASET_VERSION = "v0.1.10"
EVALPLUS_COMMIT = "e5d0ed0bab96280b60b637ec7f15b5e4841b0cb2"
DEFAULT_DATASET = Path("capability/datasets/HumanEvalPlus-v0.1.10.jsonl.gz")

# https://github.com/evalplus/evalplus/blob/e5d0ed0bab96280b60b637ec7f15b5e4841b0cb2/evalplus/provider/utility.py#L3-L17
STOP = [
    "<|endoftext|>",
    "<|endofmask|>",
    "</s>",
    "\nif __name__",
    "\ndef main(",
    "\nprint(",
    "\ndef ",
    "\nclass ",
    "\nimport ",
    "\nfrom ",
    "\nassert ",
]

# https://github.com/evalplus/evalplus/blob/e5d0ed0bab96280b60b637ec7f15b5e4841b0cb2/evalplus/provider/vllm.py#L28-L34
INSTRUCT_STOP = STOP[:6] + ["\n```\n"]

# https://github.com/evalplus/evalplus/blob/e5d0ed0bab96280b60b637ec7f15b5e4841b0cb2/evalplus/codegen.py#L172-L174
INSTRUCTION = "Please provide a self-contained Python script that solves the following problem in a markdown code block:"
RESPONSE = "Below is a Python script with a self-contained function that solves the problem and passes corresponding tests:"

SAMPLING = {"temperature": 0, "max_tokens": 768, "seed": 0, "n": 1, "top_p": 1.0, "include_stop_str_in_output": False}


def model_slug(model):
    # Preserve the complete repo-qualified name without creating subdirectories.
    if not isinstance(model, str) or any(part in {"", ".", ".."} for part in model.split("/")):
        raise ValueError("Invalid model name")
    slug = model.replace("/", "__")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", slug):
        raise ValueError("Model name cannot be represented safely as a filename")
    return slug


def args_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--model", type=str, default="google/gemma-2b")
    _ = parser.add_argument("--mode", choices=("base", "instruct"), default="base")
    _ = parser.add_argument("--concurrencies", type=str, default="8,32", help="Comma-separated settings, or one value (default: 8,16)")
    _ = parser.add_argument("--repetitions", type=int, default=5, help="Runs per concurrency (default: 3)")
    _ = parser.add_argument("--schedule-seed", type=int, default=1234, help="Seed for generator which determines the random order of concurrency repetitions")
    _ = parser.add_argument("--base_url", type=str, default="http://127.0.0.1:8000/v1/completions")
    _ = parser.add_argument("--tokenizer-revision", help="Exact cached tokenizer commit (required for instruct mode)")
    _ = parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    _ = parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for this study")
    _ = parser.add_argument("--timeout", type=int, default=300)
    _ = parser.add_argument("--grace-seconds", type=int, default=60, help="Pause between active generation runs, outside measured generation time")
    _ = parser.add_argument("--dry-run", action="store_true", help="Print the run plan without reading data, writing files or calling the server")
    args = parser.parse_args()

    if args.timeout < 1 or args.repetitions < 1:
        parser.error("--timeout and --repetitions must be positive")
    if args.grace_seconds < 0:
        parser.error("--grace-seconds must be non-negative")

    values = args.concurrencies.split(",")
    if any(not re.fullmatch(r"[1-9]\d*", value.strip()) for value in values):
        parser.error("--concurrencies must contain comma-separated positive integers")
    args.concurrencies = sorted(int(value) for value in values)

    if len(set(args.concurrencies)) != len(args.concurrencies):
        parser.error("Concurrencies must be distinct")

    # Check supplied model name
    try:
        model_slug(args.model)
    except ValueError as exc:
        parser.error(str(exc))

    if args.mode == "instruct" and args.tokenizer_revision is None:
        parser.error("Instruct mode requires an exact --tokenizer-revision")
    if args.tokenizer_revision is not None and not re.fullmatch(r"[0-9a-f]{40}", args.tokenizer_revision):
        parser.error("Tokenizer revision must be an exact 40-character commit")

    return args


def tasks_from_dataset(path):
    raw: bytes = gzip.decompress(path.read_bytes())

    if hashlib.md5(raw).hexdigest() != DATASET_MD5:
        raise ValueError("Dataset does not match pinned HumanEval+ v0.1.10 MD5")

    tasks = [json.loads(line) for line in raw.splitlines() if line.strip()]
    ids = [task["task_id"] for task in tasks]

    if len(tasks) != 164 or set(ids) != {f"HumanEval/{i}" for i in range(164)}:
        raise ValueError("Expected exactly 164 distinct HumanEval tasks")

    return tasks, ids


def atomic_text(path, content):
    pending = path.with_name(path.name + ".tmp")
    pending.write_text(content, encoding="utf-8")
    pending.replace(path)


def load_evalplus():
    # https://github.com/evalplus/evalplus/blob/e5d0ed0bab96280b60b637ec7f15b5e4841b0cb2/evalplus/sanitize.py#L157-L161
    try:
        origin = metadata.distribution("evalplus").read_text("direct_url.json")
        commit = json.loads(origin or "{}").get("vcs_info", {}).get("commit_id")
        if commit != EVALPLUS_COMMIT:
            raise ValueError("Installed EvalPlus has no matching commit provenance")

        return import_module("evalplus.sanitize").sanitize

    except (ImportError, ValueError) as exc:
        raise RuntimeError(f"Generation requires local EvalPlus commit {EVALPLUS_COMMIT}") from exc


def request_completion(task, args):
    # https://github.com/evalplus/evalplus/blob/e5d0ed0bab96280b60b637ec7f15b5e4841b0cb2/evalplus/codegen.py#L78-L105
    prompt = task["prompt"].strip() + "\n"
    if args.mode == "instruct":
        # https://github.com/evalplus/evalplus/blob/e5d0ed0bab96280b60b637ec7f15b5e4841b0cb2/evalplus/provider/utility.py#L23-L53
        splitter = "-[[]]-this-is-really-our-highest-priority-[[]]-"
        messages = [{"role": "user", "content": f"{INSTRUCTION}\n```\n{prompt}```\n"}, {"role": "assistant", "content": f"{RESPONSE}\n```python\n{splitter}\n```\n"}]
        rendered = args.tokenizer.apply_chat_template(messages, tokenize=False)
        if not isinstance(rendered, str) or rendered.count(splitter) != 1:
            raise RuntimeError("Chat template did not render exactly one assistant prefill marker")
        prompt = rendered.split(splitter, 1)[0]

    payload = {
        "model": args.model,
        "prompt": prompt,
        **{key: args.generation[key] for key in (*SAMPLING, "stop", "add_special_tokens")},
    }

    req = urllib.request.Request(
        args.base_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as response:
            answer = json.load(response)

    except HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        exc.close()
        raise RuntimeError(f"{task['task_id']}: vLLM HTTP {exc.code}: {error_body}") from exc

    except URLError as exc:
        raise RuntimeError(f"{task['task_id']}: vLLM connectivity failure: {exc}") from exc

    choices = answer.get("choices") if isinstance(answer, dict) else None
    if (
        not isinstance(choices, list)
        or len(choices) != 1
        or not isinstance(choices[0], dict)
        or not isinstance(choices[0].get("text"), str)
        or choices[0].get("finish_reason") not in ("stop", "length")
        or answer.get("model", args.model) != args.model
        or answer.get("task_id", task["task_id"]) != task["task_id"]
        or answer.get("usage") is not None
        and not isinstance(answer["usage"], dict)
    ):
        raise ValueError(f"{task['task_id']}: malformed or mismatched completion response")
    choice = choices[0]
    generated = choice["text"]
    completion = generated.replace("\t", "    ")

    return {
        "task_id": task["task_id"],
        "completion": completion,
        "raw_completion": generated,
        "prompt": prompt,
        "finish_reason": choice.get("finish_reason"),
        "usage": answer.get("usage"),
    }


def generate_run(args, cell, tasks, expected_ids, campaign, pause_before=False):
    # Create run and concurrency dir
    directory = Path(cell["output_dir"])
    directory.mkdir(parents=True)

    output = Path(cell["output_path"])
    results_path = Path(cell["results_path"])
    timing_path = Path(cell["timing_path"])
    concurrency = cell["concurrency"]

    upper_bound = min(concurrency, len(tasks))
    if upper_bound < concurrency:
        print(f"WARNING: configured c{concurrency} has a client-side upper bound of {upper_bound} requests.")
    if pause_before and args.grace_seconds:
        print(f"Grace period: {args.grace_seconds}s", flush=True)
        sleep(args.grace_seconds)

    print(f"Generating concurrency={concurrency}, repetition={cell['run']}", flush=True)

    # Measure only active generation and JSONL writing.
    started_at = datetime.now(timezone.utc)
    start_clock = perf_counter()
    completed = set()
    records = []

    # Threads perform HTTP only. Generated Python is NEVER executed on the host.
    with output.open("x", encoding="utf-8") as stream, ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(request_completion, task, args): task["task_id"] for task in tasks}

        for future in as_completed(futures):
            record = future.result()
            task_id = record["task_id"]

            if task_id != futures[future] or task_id in completed:
                raise ValueError("Unexpected or duplicate completion task ID")

            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            completed.add(task_id)
            records.append(record)

            print(f"{len(completed)}/164 {task_id}", flush=True)

    elapsed_seconds = perf_counter() - start_clock
    finished_at = datetime.now(timezone.utc)

    expected_ids = set(expected_ids)

    if completed != expected_ids:
        raise RuntimeError(f"Incomplete generation: completed={len(completed)}/{len(expected_ids)}, missing={sorted(expected_ids - completed)}, unexpected={sorted(completed - expected_ids)}")

    timing = {
        "started_utc": started_at.isoformat().replace("+00:00", "Z"),
        "start_epoch_s": started_at.timestamp(),
        "finished_utc": finished_at.isoformat().replace("+00:00", "Z"),
        "end_epoch_s": finished_at.timestamp(),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "client_concurrency_upper_bound": upper_bound,
    }

    # https://github.com/evalplus/evalplus/blob/e5d0ed0bab96280b60b637ec7f15b5e4841b0cb2/evalplus/codegen.py#L93-L105
    # Sanitize only after raw responses are saved, outside the measured HTTP window.
    entry_points = {task["task_id"]: task["entry_point"] for task in tasks}
    for record in records:
        prefix = record["prompt"] if args.mode == "base" else ""
        record["solution"] = args.sanitize((prefix + record["raw_completion"]).replace("\t", "    "), entrypoint=entry_points[record["task_id"]])
        if not isinstance(record["solution"], str):
            raise ValueError("EvalPlus sanitizer did not return a string")
    atomic_text(output, "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records))
    generated_sha256 = hashlib.sha256(output.read_bytes()).hexdigest()

    # Save timing only after successful generation and validation.
    timing_text = f"started_utc={timing['started_utc']}\nstart_epoch_s={timing['start_epoch_s']:.6f}\nfinished_utc={timing['finished_utc']}\nend_epoch_s={timing['end_epoch_s']:.6f}\nelapsed_seconds={timing['elapsed_seconds']:.3f}\nstatus=completed\ngrace_seconds={args.grace_seconds}\n"
    timing_path.write_text(timing_text, encoding="utf-8")
    Path(cell["elapsed_path"]).write_text(f"{timing['elapsed_seconds']:.3f}\n", encoding="utf-8")
    print(f"Generation duration: {timing['elapsed_seconds']:.3f}s")

    generation = {
        **{key: campaign[key] for key in ("configs", "evalplus_commit", "script_sha256")},
        "status": "generated",
        "config": {**campaign["config"], "model_args": {**campaign["config"]["model_args"], "num_concurrent": concurrency}},
        "n-samples": {"humanevalplus": {"original": len(tasks), "effective": len(records)}},
        "date": timing["start_epoch_s"],
        "generated_sha256": generated_sha256,
        "generation_timing": timing,
    }

    atomic_text(results_path, json.dumps(generation, indent=2, ensure_ascii=False) + "\n")

    print(f"Completed: {output}")
    print(f"Generation metadata: {results_path}")
    print(f"Timing: {timing_path}")
    return timing


def generate_config(args):
    base = args.mode == "base"
    generation = {
        **{key: value for key, value in SAMPLING.items() if key != "seed"},
        "mode": args.mode,
        "prompt": "dataset prompt stripped plus newline" if base else "EvalPlus chat template with assistant prefill",
        "add_special_tokens": base,
        "stop": STOP if base else INSTRUCT_STOP,
        "sanitizer_commit": EVALPLUS_COMMIT,
    }

    slug = model_slug(args.model)
    date = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S.%fZ")

    config = {
        "model": "local-completions",
        "model_args": {"model": args.model, "base_url": args.base_url, "tokenizer": args.model if not base else None, "seed": SAMPLING["seed"], "tokenizer_revision": args.tokenizer_revision},
        "timeout": args.timeout,
        "grace_seconds": args.grace_seconds,
    }
    task_config = {"dataset_path": str(args.dataset.resolve()), "dataset_version": DATASET_VERSION, "dataset_md5": DATASET_MD5, "num_fewshot": 0, "generation_kwargs": generation}

    cells = []
    rng = random.Random(args.schedule_seed)

    for run in range(1, args.repetitions + 1):
        block = args.concurrencies.copy()
        rng.shuffle(block)

        for concurrency in block:
            directory = args.output_dir / f"c{concurrency}" / f"run-{run}" / slug
            output = directory / f"generated_humanevalplus_{date}.jsonl"

            cells.append({"concurrency": concurrency, "run": run, "output_dir": str(directory), "output_path": str(output), "results_path": str(directory / f"results_{date}.json"), "timing_path": str(directory.parent / "date.txt"), "elapsed_path": str(directory.parent / "time.txt")})

    return {
        "version": 3,
        "design": "randomized_complete_blocks",
        "date": date,
        "output_dir": str(args.output_dir),
        "model_name_sanitized": slug,
        "schedule_seed": args.schedule_seed,
        "concurrencies": args.concurrencies,
        "repetitions": args.repetitions,
        "cells": cells,
        "config": config,
        "configs": {"humanevalplus": task_config},
        "evalplus_commit": EVALPLUS_COMMIT,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def main():
    args = args_parser()

    if args.output_dir.exists() or args.output_dir.is_symlink():
        raise SystemExit(f"Campaign output already exists: {args.output_dir}. Use a new --output-dir.")

    generation_config = generate_config(args)
    cells = generation_config["cells"]
    if args.dry_run:
        for cell in cells:
            print(f"PLAN concurrency={cell['concurrency']} run={cell['run']}: {cell['output_path']}")
        return

    args.generation = {**generation_config["configs"]["humanevalplus"]["generation_kwargs"], "seed": generation_config["config"]["model_args"]["seed"]}
    tasks, ids = tasks_from_dataset(args.dataset)
    args.sanitize = load_evalplus()

    if args.mode == "instruct":
        # https://github.com/evalplus/evalplus/blob/e5d0ed0bab96280b60b637ec7f15b5e4841b0cb2/evalplus/provider/vllm.py#L28-L33
        tokenizer = import_module("transformers").AutoTokenizer
        args.tokenizer = tokenizer.from_pretrained(args.model, revision=args.tokenizer_revision, use_fast=False, local_files_only=True, trust_remote_code=False)
        if not args.tokenizer.chat_template:
            raise ValueError("Instruct mode requires a tokenizer with a chat template")

    args.output_dir.mkdir(parents=True)
    schedule_path = args.output_dir / "run_schedule.tsv"
    with schedule_path.open("x", encoding="utf-8", newline="") as stream:
        schedule = csv.writer(stream, delimiter="\t", lineterminator="\n")
        schedule.writerow(("planned_sequence", "schedule_seed", "concurrency", "repetition", "output_dir"))
        for sequence, cell in enumerate(cells, start=1):
            schedule.writerow((sequence, args.schedule_seed, cell["concurrency"], cell["run"], Path(cell["timing_path"]).parent))
    atomic_text(schedule_path.with_name("run_schedule.tsv.sha256"), hashlib.sha256(schedule_path.read_bytes()).hexdigest() + "\n")

    with (args.output_dir / "run_windows.tsv").open("x", encoding="utf-8", newline="") as stream:
        windows = csv.writer(stream, delimiter="\t", lineterminator="\n")
        windows.writerow(("tasks", "model", "concurrency", "repetition", "status", "exit_code", "started_utc", "finished_utc", "start_epoch_s", "end_epoch_s", "elapsed_seconds", "output_dir"))
        stream.flush()
        for index, cell in enumerate(cells):
            timing = generate_run(args, cell, tasks, ids, generation_config, pause_before=index > 0)
            windows.writerow(("humanevalplus", args.model, cell["concurrency"], cell["run"], "completed", "", timing["started_utc"], timing["finished_utc"], f"{timing['start_epoch_s']:.6f}", f"{timing['end_epoch_s']:.6f}", f"{timing['elapsed_seconds']:.3f}", Path(cell["timing_path"]).parent))
            stream.flush()


if __name__ == "__main__":
    main()
