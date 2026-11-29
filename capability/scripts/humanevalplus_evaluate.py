"""Score generated HumanEval+ completions inside a disposable, offline QEMU VM.

Run from the llm_benchmarks repository root:
  python capability/scripts/humanevalplus_evaluate.py --input capability/results/humanevalplus/gemma-2b --yes-reset
  python capability/scripts/humanevalplus_evaluate.py --input capability/results/humanevalplus/gemma-2b/c8/run-1 --dry-run

--input accepts a campaign, cN, run, or model directory, or a generated JSONL file.
Timestamped runs publish samples_humaneval_<stamp>.json beside the generated
JSONL and add scores to the existing results_<stamp>.json.
Only the timestamped layout is supported. Scored runs are skipped.
--dry-run validates inputs without sudo, VM changes, generated-code execution or writes.
Requires: sudo, virsh, virt-copy-in, virt-customize, virt-cat.
The working QCOW2 disk is REPLACED for each run. The baseline is preserved.
"""

import argparse
import gzip
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

VM_IMAGE_DIRECTORY = Path("/var/lib/libvirt/images")
VM_DEFAULT_BASELINE = VM_IMAGE_DIRECTORY / "humaneval-sandbox-runner-baseline.qcow2"
VM_DEFAULT_WORKING_DISK = VM_IMAGE_DIRECTORY / "humaneval-sandbox.qcow2"
VM_DEFAULT = "humaneval-sandbox"
LIBVIRT_CONNECTION = "qemu:///system"
DATASET_MD5 = "fe585eb4df8c88d844eeb463ea4d0302"
DATASET_VERSION = "v0.1.10"
DATASET_PATH = Path(__file__).resolve().parents[1] / f"datasets/HumanEvalPlus-{DATASET_VERSION}.jsonl.gz"
EVALPLUS_COMMIT = "e5d0ed0bab96280b60b637ec7f15b5e4841b0cb2"
EVAL_STATUSES = ("pass", "fail", "timeout")
GUEST_BENCH_DIRECTORY = "/home/ubuntu/humaneval-bench"
GUEST_RESULT_PATH = f"{GUEST_BENCH_DIRECTORY}/samples_eval_results.json"
STAMPED_NAME_PATTERN = re.compile(r"generated_humaneval_([A-Za-z0-9][A-Za-z0-9._+-]*)\.jsonl")
CONCURRENCY_PATTERN = re.compile(r"c([1-9]\d*)")
RUN_DIRECTORY_PATTERN = re.compile(r"run-([1-9]\d*)")
EXPECTED_TASK_IDS = {f"HumanEval/{i}" for i in range(164)}


def args_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Campaign, run, cuoncurrency, or model directory, or generated JSONL file")
    parser.add_argument("--vm", type=str, default=VM_DEFAULT, help="Name of the disposable VM to boot for evaluation")
    parser.add_argument("--baseline", type=Path, default=VM_DEFAULT_BASELINE)
    parser.add_argument("--working-disk", type=Path, default=VM_DEFAULT_WORKING_DISK)
    parser.add_argument("--timeout", type=int, default=7800, help="VM runtime limit in seconds")
    parser.add_argument("--shutdown-timeout", type=int, default=120)
    parser.add_argument("--yes-reset", action="store_true", help="Explicitly authorize replacement of the disposable working QCOW2 disk")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and print jobs without sudo, VM changes or result writes")

    args = parser.parse_args()
    if args.timeout < 1 or args.shutdown_timeout < 1:
        parser.error("Timeouts must be positive")

    if not args.yes_reset and not args.dry_run:
        parser.error("This replaces the disposable working disk. Specify --yes-reset")

    return args


def run_command(*args, capture=False):
    return subprocess.run(
        [str(value) for value in args],
        check=True,
        text=True,
        capture_output=capture,
    )


def privileged(*args, capture=False):
    return run_command("sudo", *args, capture=capture)


def virsh(*args, capture=False):
    return privileged("virsh", "-c", LIBVIRT_CONNECTION, *args, capture=capture)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_generated(path):
    if not path.is_file():
        raise ValueError(f"Input must be a regular JSONL file: {path}")
    snapshot = path.read_bytes()
    samples = {}
    for line_number, line in enumerate(snapshot.splitlines(), 1):
        try:
            record = json.loads(line)
            task_id = record["task_id"]
            if task_id not in EXPECTED_TASK_IDS or task_id in samples or not all(isinstance(record.get(key), str) for key in ("solution", "prompt", "raw_completion")) or "usage" not in record:
                raise ValueError("invalid or duplicate sample")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
        samples[task_id] = record
    if samples.keys() != EXPECTED_TASK_IDS:
        raise ValueError(f"Expected 164 distinct tasks in {path}; found {len(samples)}")
    return snapshot, samples


def dataset_prompts():
    prompts, digest = {}, hashlib.md5()
    with gzip.open(DATASET_PATH, "rb") as stream:
        for line in stream:
            digest.update(line)
            document = json.loads(line)
            prompts[document["task_id"]] = document["prompt"]
    if digest.hexdigest() != DATASET_MD5 or prompts.keys() != EXPECTED_TASK_IDS:
        raise ValueError("Local HumanEval+ dataset does not match the pinned dataset")
    return prompts


def unique_json_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON object fields")
    return result


def validate_guest_results(raw, expected_solutions):
    document = json.loads(raw, object_pairs_hook=unique_json_object)

    if not isinstance(document, dict):
        raise ValueError("Incorrect EvalPlus result structure")

    evaluations = document.get("eval")

    if document.get("hash") != DATASET_MD5 or not isinstance(evaluations, dict):
        raise ValueError("Incorrect dataset hash or EvalPlus result structure")
    if set(evaluations) != EXPECTED_TASK_IDS:
        raise ValueError("EvalPlus results do not contain all 164 tasks")

    base_passed = 0
    plus_passed = 0

    for task_id, outcomes in evaluations.items():
        if not isinstance(outcomes, list) or len(outcomes) != 1:
            raise ValueError(f"Expected one evaluated completion for {task_id}")

        outcome = outcomes[0]

        if not isinstance(outcome, dict) or outcome.get("task_id") != task_id:
            raise ValueError(f"Wrong task_id inside evaluation for {task_id}")
        if not all(outcome.get(field) in EVAL_STATUSES for field in ("base_status", "plus_status")):
            raise ValueError(f"Missing or invalid evaluation status for {task_id}")
        if outcome.get("solution") != expected_solutions[task_id]:
            raise ValueError(f"Wrong evaluated solution for {task_id}")

        base_passed += outcome["base_status"] == "pass"
        plus_passed += outcome["base_status"] == outcome["plus_status"] == "pass"

    return {task_id: outcomes[0] for task_id, outcomes in evaluations.items()}, (base_passed, plus_passed)


def read_run(path, results_path, samples_path, concurrency):
    if results_path.is_symlink() or not results_path.is_file():
        raise ValueError(f"Missing or unsafe run metadata: {results_path}")

    raw_metadata = results_path.read_bytes()
    metadata = json.loads(raw_metadata)

    if isinstance(metadata, dict) and metadata.get("status") == "completed":
        # check if generated samples match the sha245 from the metadata
        if not (samples_path.is_file() and "results" in metadata and sha256(samples_path) == metadata.get("samples_sha256")):
            raise ValueError(f"Completed results do not match scored samples: {results_path}")
        return None

    snapshot, records = read_generated(path)
    try:
        model_args = metadata["config"]["model_args"]
        task = metadata["configs"]["humanevalplus"]
        settings = task["generation_kwargs"]
        if (
            metadata["status"] != "generated"
            or "results" in metadata
            or metadata["generated_sha256"] != hashlib.sha256(snapshot).hexdigest()
            or metadata["evalplus_commit"] != EVALPLUS_COMMIT
            or task["dataset_md5"] != DATASET_MD5
            or settings["sanitizer_commit"] != EVALPLUS_COMMIT
            or model_args["num_concurrent"] != concurrency
            or model_args["model"].replace("/", "__") != path.parent.name
        ):
            raise ValueError("metadata does not describe the generated input")
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid generation metadata: {results_path}") from exc
    if samples_path.exists():
        raise ValueError(f"Partial scored output; refusing overwrite: {samples_path}")
    return snapshot, records, metadata, raw_metadata


def vm_xml(vm):
    xml_text = virsh("dumpxml", "--inactive", vm, capture=True).stdout
    return ET.fromstring(xml_text)


def verify_working_disk(vm_config, working_disk):
    disk_paths = []
    for disk in vm_config.findall("./devices/disk"):
        if disk.get("device") != "disk":
            continue
        source = disk.find("source")
        if source is not None and source.get("file"):
            disk_paths.append(Path(source.get("file")))
    if disk_paths != [working_disk]:
        raise RuntimeError(f"VM must use exactly one expected disk ({working_disk}); found: {disk_paths}")


def detach_network(vm):
    vm_config = vm_xml(vm)
    for interface in vm_config.findall("./devices/interface"):
        interface_type = interface.get("type")
        mac = interface.find("mac")
        if interface_type != "network" or mac is None or not mac.get("address"):
            raise RuntimeError("Unexpected VM network interface; refusing automatic modification")
        virsh("detach-interface", vm, "network", "--mac", mac.get("address"), "--config")

    vm_config = vm_xml(vm)
    if vm_config.findall("./devices/interface"):
        raise RuntimeError("VM still has a network interface in its inactive configuration")
    for device in ("hostdev", "filesystem", "vsock", "redirdev"):
        if vm_config.findall(f"./devices/{device}"):
            raise RuntimeError(f"Unexpected VM {device} device; verify isolation before boot")

    print("VM network isolation verified in persistent configuration", flush=True)


def vm_state(vm):
    return virsh("domstate", vm, capture=True).stdout.strip()


def wait_for_shutdown(vm, timeout, force_at_timeout=False):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if vm_state(vm) == "shut off":
            return
        time.sleep(2)

    if force_at_timeout:
        print("ERROR: VM runtime limit reached; forcing the sandbox off", flush=True)
        virsh("destroy", vm)
        raise TimeoutError("Benchmark VM exceeded its runtime limit")
    raise TimeoutError(f"VM {vm} did not shut down within {timeout} seconds")


def ensure_vm_stopped(vm, timeout):
    if vm_state(vm) == "shut off":
        return
    print("VM is running: requesting graceful shutdown before disk reset", flush=True)
    virsh("shutdown", vm)
    wait_for_shutdown(vm, timeout)


def jobs_from_args(args):
    selected = args.input.absolute()

    if selected.is_file():
        candidates = [selected]
    elif selected.is_dir():
        # Bounded discovery: campaign, concurrency, run, or model directory.
        candidates = [path for prefix in ("c*/run-*/*/", "run-*/*/", "*/", "") for path in selected.glob(prefix + "generated_humaneval_*.jsonl")]
    else:
        raise FileNotFoundError(f"Input does not exist: {selected}")

    jobs = []
    for path in candidates:
        stamp = STAMPED_NAME_PATTERN.fullmatch(path.name)
        run = RUN_DIRECTORY_PATTERN.fullmatch(path.parent.parent.name)
        concurrency = CONCURRENCY_PATTERN.fullmatch(path.parent.parent.parent.name)

        if not (stamp and run and concurrency) or ".replaced" in path.parts:
            raise ValueError(f"Expected cN/run-R/model/generated_humaneval_<stamp>.jsonl: {path}")

        results_path = path.with_name(f"results_{stamp[1]}.json")
        samples_path = path.with_name(f"samples_humaneval_{stamp[1]}.json")
        jobs.append((int(concurrency[1]), int(run[1]), path, results_path, samples_path))
    if not jobs:
        raise ValueError(f"No matching generated runs found at {selected}")
    return sorted(jobs)


def prepare_working_disk(args, generated_path, temporary_dir):
    working_disk = args.working_disk
    baseline = args.baseline

    if baseline == working_disk:
        raise RuntimeError("Baseline and working disk must differ")
    if baseline.is_symlink() or not baseline.is_file():
        raise RuntimeError("Baseline is missing or is a symlink")
    if working_disk.is_symlink():
        raise RuntimeError("Refusing to replace a symlinked working disk")
    if working_disk.exists() and not working_disk.is_file():
        raise RuntimeError("Working disk exists but is not a regular file")

    verify_working_disk(vm_xml(args.vm), working_disk)
    if vm_state(args.vm) != "shut off":
        raise RuntimeError("VM must be shut off before manipulating its disk")

    print("Restoring the disposable working disk from the read-only baseline", flush=True)

    privileged("rm", "-f", "--", working_disk)
    privileged("cp", "--reflink=auto", "--", baseline, working_disk)
    privileged("chmod", "600", working_disk)

    # Transfer data into the powered-off guest, never execute it on the host.
    transfer_path = Path(temporary_dir) / "samples.jsonl"
    shutil.copyfile(generated_path, transfer_path)
    transfer_path.chmod(0o644)
    privileged(
        "virt-copy-in",
        "--format=qcow2",
        "-a",
        working_disk,
        transfer_path,
        GUEST_BENCH_DIRECTORY,
    )

    # Automatically shut down the guest after the benchmark service stops.
    # ExecStopPost= runs after success or failure; '+' grants only this trusted
    # systemctl operation the privileges required for a clean shutdown.
    dropin_path = Path(temporary_dir) / "90-auto-poweroff.conf"
    dropin_path.write_text(
        "[Service]\nExecStopPost=+/usr/bin/systemctl --no-block poweroff\n",
        encoding="utf-8",
    )
    dropin_path.chmod(0o644)
    guest_dropin_dir = "/etc/systemd/system/humaneval-bench.service.d"
    guest_dropin_path = f"{guest_dropin_dir}/{dropin_path.name}"
    privileged(
        "virt-customize",
        "--no-network",
        "--format",
        "qcow2",
        "-a",
        working_disk,
        "--mkdir",
        guest_dropin_dir,
        "--copy-in",
        f"{dropin_path}:{guest_dropin_dir}",
        "--chown",
        f"0:0:{guest_dropin_path}",
        "--chmod",
        f"0644:{guest_dropin_path}",
    )


def evaluate_in_vm(args, generated_path, snapshot):
    with tempfile.TemporaryDirectory(prefix="humanevalplus-eval-") as temporary_dir:
        # Stage exactly the bytes whose hash and solutions were validated.
        transfer_source = Path(temporary_dir) / "validated.jsonl"
        transfer_source.write_bytes(snapshot)

        ensure_vm_stopped(args.vm, args.shutdown_timeout)
        prepare_working_disk(args, transfer_source, temporary_dir)
        detach_network(args.vm)

        print(f"Booting offline VM to evaluate {generated_path.name}", flush=True)
        print(f"Monitor: sudo virsh -c {LIBVIRT_CONNECTION} console {args.vm}", flush=True)

        started = time.monotonic()

        virsh("start", args.vm)
        wait_for_shutdown(args.vm, args.timeout, force_at_timeout=True)

        duration = time.monotonic() - started

        # Extract JSON from the *stopped* guest via libguestfs.
        raw = subprocess.run(
            ["sudo", "virt-cat", "--format=qcow2", "-a", str(args.working_disk), GUEST_RESULT_PATH],
            check=True,
            capture_output=True,
        ).stdout
        return raw, duration


def evaluate_job(args, generated_path, results_path, samples_path, inputs, prompts):
    snapshot, records, metadata, raw_metadata = inputs
    solutions = {task_id: record["solution"] for task_id, record in records.items()}

    raw, duration = evaluate_in_vm(args, generated_path, snapshot)
    outcomes, (base_passed, plus_passed) = validate_guest_results(raw, solutions)

    if results_path.is_symlink() or results_path.read_bytes() != raw_metadata:
        raise RuntimeError(f"Run metadata changed during evaluation: {results_path}")

    samples = []
    for task_id, record in records.items():
        base, plus = (outcomes[task_id][key] for key in ("base_status", "plus_status"))
        samples.append(
            {
                "doc": {"task_id": task_id},
                "resps": [[record["raw_completion"]]],
                "doc_hash": hashlib.sha256(prompts[task_id].encode()).hexdigest(),
                "prompt_hash": hashlib.sha256(record["prompt"].encode()).hexdigest(),
                "solution": record["solution"],
                "usage": record["usage"],
                "base_status": base,
                "plus_status": plus,
                "pass@1": int(base == "pass"),
                "pass@1_plus": int(base == plus == "pass"),
            }
        )
    with samples_path.open("x", encoding="utf-8") as stream:
        json.dump(samples, stream, ensure_ascii=False, allow_nan=False)
    metadata.update(status="completed", samples_sha256=sha256(samples_path), vm_runtime_seconds=round(duration, 2), evalplus_commit_verified_in_guest=False, results={"humanevalplus": {"pass@1,none": base_passed / len(records), "pass@1_plus,none": plus_passed / len(records)}})
    # Publish the completion marker only after the scored samples are written.
    with tempfile.NamedTemporaryFile(dir=results_path.parent, delete=False) as pending:
        try:
            pending.write((json.dumps(metadata, indent=2, allow_nan=False) + "\n").encode())
            pending.flush()
            Path(pending.name).replace(results_path)
        finally:
            Path(pending.name).unlink(missing_ok=True)
    print(f"Saved: {samples_path} and {results_path}", flush=True)


def main():
    args = args_parser()
    jobs = []

    # Check if required cli tools for interacting with the VM are available
    for tool_name in ("sudo", "virsh", "virt-copy-in", "virt-customize", "virt-cat"):
        if shutil.which(tool_name) is None:
            raise RuntimeError(f"Required tool is missing: {tool_name}")

    # Validate before sudo and keep the validated bytes for the VM transfer.
    for concurrency, run, generated, results, samples in jobs_from_args(args):
        inputs = read_run(generated, results, samples, concurrency)
        if inputs is None:
            print(f"Skipping already evaluated run: {results}", flush=True)
        elif args.dry_run:
            print(f"PLAN concurrency={concurrency} run={run}: {generated} -> {results}")
        else:
            jobs.append((concurrency, run, generated, results, samples, inputs))
    if not jobs:
        return

    prompts = dataset_prompts()

    if args.baseline == args.working_disk:
        raise RuntimeError("Never use the baseline as the VM working disk")

    print(f"Preparing {len(jobs)} evaluation run(s)", flush=True)

    run_command("sudo", "-v")

    for number, (concurrency, run, generated, results, samples, inputs) in enumerate(jobs, 1):
        print(f"\n[{number}/{len(jobs)}] Evaluating concurrency={concurrency}, repetition={run}: {generated}", flush=True)
        evaluate_job(args, generated, results, samples, inputs, prompts)

    print("Finished. The working VM remains stopped and the baseline is unchanged.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, subprocess.CalledProcessError, TimeoutError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
