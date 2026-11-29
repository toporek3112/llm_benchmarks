#!/usr/bin/env python3

import argparse
import csv
import json
import os
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import urlopen

VERSION_ENDPOINTS = {
    "vllm": ("/version",),
    "ollama": ("/api/version",),
    "sglang": ("/server_info", "/get_server_info"),
}


def read_engine_version(engine, server_url):
    url = urlsplit(server_url)
    if url.scheme not in ("http", "https") or not url.hostname or url.username is not None or url.query or url.fragment:
        raise ValueError("Use an HTTP(S) server base URL without credentials, a query, or a fragment")

    endpoints = VERSION_ENDPOINTS[engine]
    for endpoint in endpoints:
        version_url = server_url.rstrip("/") + endpoint
        try:
            with urlopen(version_url, timeout=10) as response:
                payload = json.load(response)
        except HTTPError as error:
            if error.code == 404 and endpoint != endpoints[-1]:
                continue
            raise

        version = payload.get("version") if isinstance(payload, dict) else None
        if not isinstance(version, str) or not version.strip():
            raise ValueError(f"{version_url} did not return a version string")

        return {"name": engine, "version": version.strip(), "version_url": version_url}


def read_gpus(command, gpu_uuids):
    inventory = subprocess.check_output(
        [
            *command,
            "nvidia-smi",
            "--query-gpu=name,uuid,compute_cap,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    gpus = {}
    for name, uuid, capability, memory, driver in csv.reader(inventory.splitlines(), skipinitialspace=True):
        gpus[uuid] = {
            "name": name,
            "uuid": uuid,
            "compute_capability": capability,
            "memory_total_mib": int(memory),
            "driver_version": driver,
        }

    if not gpus:
        raise ValueError("No NVIDIA GPUs found")
    if not gpu_uuids and len(gpus) > 1:
        choices = ", ".join(f"{gpu['name']} ({uuid})" for uuid, gpu in gpus.items())
        raise ValueError(f"Pass --gpu-uuid for each GPU assigned to inference. Available GPUs: {choices}")
    if len(gpu_uuids) != len(set(gpu_uuids)):
        raise ValueError("GPU UUIDs must be unique")
    missing = [uuid for uuid in gpu_uuids if uuid not in gpus]
    if missing:
        raise ValueError(f"GPU UUIDs unavailable: {', '.join(missing)}")
    return [gpus[uuid] for uuid in (gpu_uuids or gpus)]


def inspect_container(container):
    container_id, image_id, image_reference = subprocess.check_output(
        [
            "docker",
            "container",
            "inspect",
            "--format",
            "{{.Id}} {{.Image}} {{.Config.Image}}",
            "--",
            container,
        ],
        text=True,
    ).split()
    repo_digests = subprocess.check_output(
        [
            "docker",
            "image",
            "inspect",
            "--format",
            "{{json .RepoDigests}}",
            image_id,
        ],
        text=True,
    )
    return {
        "type": "docker",
        "container": container,
        "container_id": container_id,
        "image_id": image_id,
        "image_reference": image_reference,
        "image_repo_digests": json.loads(repo_digests) or [],
    }


def write_metadata(output, metadata):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as temporary:
        try:
            json.dump(metadata, temporary, indent=2)
            temporary.write("\n")
            temporary.flush()
            os.link(temporary.name, output)
        finally:
            os.unlink(temporary.name)


def main():
    parser = argparse.ArgumentParser(description="Capture hardware and engine metadata on the inference host.")
    parser.add_argument("--engine", choices=VERSION_ENDPOINTS)
    parser.add_argument("--server_url", type=str, help="Base URL of the running inference server, e.g. http://127.0.0.1:8001")
    parser.add_argument("--output", type=Path, help="Path for a new hardware.json file")

    runtime_options = parser.add_mutually_exclusive_group()
    runtime_options.add_argument("--container", help="Running local Docker container serving this URL")
    runtime_options.add_argument("--conda-env", help="Conda environment serving this URL")

    parser.add_argument("--gpu-uuid", action="append", default=[], help="GPU assigned to inference, repeat as needed")

    args = parser.parse_args()

    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(f"Output already exists: {args.output}")

    engine = read_engine_version(args.engine, args.server_url)
    gpu_command = []
    runtime = {"type": "native"}

    if args.container:
        runtime = inspect_container(args.container)
        gpu_command = ["docker", "exec", runtime["container_id"]]
    elif args.conda_env:
        runtime = {"type": "conda", "conda_environment": args.conda_env}

    write_metadata(
        args.output,
        {
            "schema_version": 2,
            "captured_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "inference_host": socket.gethostname(),
            "gpus": read_gpus(gpu_command, args.gpu_uuid),
            "runtime": runtime,
            "engine": engine,
        },
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        sys.exit(f"ERROR: {error}")
