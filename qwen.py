#!/usr/bin/env python3
"""One-command local deployment of the pinned, two-GPU Qwen4 profile."""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import platform
import re
import secrets
import socket
import subprocess as sp
import sys
import urllib.error
import urllib.request
from pathlib import Path

import weights

ROOT = Path(__file__).resolve().parent
IMAGE = json.loads((ROOT / "engine.lock.json").read_bytes())["image"]
CACHE = ROOT / "data" / "cache"
MODEL = ROOT / "data" / "model"
KEY = ROOT / ".local" / "api_key"
DEFAULTS = {"DGQ_GPU0": "0", "DGQ_GPU1": "1", "DGQ_PORT": "8000", "DGQ_MODEL": "qwen4"}
PROBE = """
import torch
if torch.cuda.device_count() != 2:
    raise SystemExit("Expected exactly two visible GPUs")
for i in range(2):
    if torch.cuda.get_device_capability(i) != (8, 9):
        raise SystemExit("This optimized build requires SM89")
    free, total = torch.cuda.mem_get_info(i)
    print(torch.cuda.get_device_name(i), free // 2**20, "MiB free")
    if total < 47000 * 2**20 or free < 0.92 * total:
        raise SystemExit("Need two 48 GiB cards with at least 92% VRAM available")
    if (torch.ones(1, device=f"cuda:{i}") + 1).item() != 2:
        raise SystemExit("CUDA smoke check failed")
"""


def run(*args, capture=False, **kwargs):
    result = sp.run(
        [str(s) for s in args],
        cwd=ROOT,
        check=True,
        text=True,
        stdout=sp.PIPE if capture else None,
        **kwargs,
    )
    return result.stdout.strip() if capture else None


def settings():
    cfg = {k: os.environ.get(k) or v for k, v in DEFAULTS.items()}
    for key in ("DGQ_GPU0", "DGQ_GPU1"):
        if not re.fullmatch(r"0|[1-9][0-9]*", cfg[key]):
            raise ValueError(f"{key} must be a nonnegative GPU index")
    if cfg["DGQ_GPU0"] == cfg["DGQ_GPU1"]:
        raise ValueError("Select two distinct GPUs")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._/-]{0,127}", cfg["DGQ_MODEL"]):
        raise ValueError("Invalid DGQ_MODEL")
    if (
        not re.fullmatch(r"[1-9][0-9]{0,4}", cfg["DGQ_PORT"])
        or int(cfg["DGQ_PORT"]) > 65535
    ):
        raise ValueError("Invalid DGQ_PORT")
    return cfg


def compose(cfg, stock, *args, capture=False):
    file = "compose.stock.yaml" if stock else "compose.yaml"
    return run(
        "docker",
        "compose",
        "-p",
        "dgqwen4",
        "-f",
        file,
        *args,
        capture=capture,
        env={**os.environ, **cfg},
    )


def ensure_image():
    probe = sp.run(
        ["docker", "image", "inspect", IMAGE],
        cwd=ROOT,
        stdout=sp.DEVNULL,
        stderr=sp.DEVNULL,
        check=False,
    )
    if probe.returncode:
        run("docker", "pull", IMAGE)


def ensure_key():
    KEY.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if KEY.is_symlink() or KEY.parent.is_symlink():
        raise ValueError("Refusing to use a symlink for local secrets")
    if not KEY.exists():
        fd = os.open(KEY, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w") as stream:
            stream.write(secrets.token_hex(32) + "\n")
    if (
        not KEY.is_file()
        or KEY.stat().st_mode & 0o077
        or not re.fullmatch(r"[0-9a-f]{64}\n?", KEY.read_text(encoding="ascii"))
    ):
        raise ValueError("Check .local/api_key (64 hex characters, mode 0600)")


def prepare(offline=False):
    ensure_key()
    if MODEL.is_symlink():
        raise ValueError("Expected data/model to be a directory")
    if not MODEL.exists():
        weights.check_space(CACHE)
        if not offline:
            ensure_image()
            run(
                "docker",
                "run",
                "--rm",
                "--pull=never",
                "--user",
                f"{os.getuid()}:{os.getgid()}",
                "-e",
                "HOME=/tmp",
                "-e",
                "HF_HOME=/tmp/hf",
                "-v",
                f"{CACHE.resolve()}:/cache",
                "-v",
                f"{ROOT / 'weights.py'}:/fetch/weights.py:ro",
                "-v",
                f"{ROOT / 'model.lock.json'}:/fetch/model.lock.json:ro",
                "--entrypoint",
                "python3",
                IMAGE,
                "-B",
                "/fetch/weights.py",
            )
    weights.assemble(CACHE, MODEL)


def validate_gpus(rows, ids):
    devices = {}
    for fields in csv.reader(rows.splitlines(), skipinitialspace=True):
        index, name, cap, total, free, driver = (f.strip() for f in fields)
        devices[index] = (name, cap, int(total), int(free), driver)
    for index in ids:
        if index not in devices:
            raise ValueError(f"GPU {index} is missing, see nvidia-smi -L")
        name, cap, total, free, driver = devices[index]
        print(f"GPU {index}: {name}, SM {cap}, {free}/{total} MiB, driver {driver}")
        if cap != "8.9" or total < 47000:
            raise ValueError(
                "Profile requires two SM89 GPUs with 48 GiB each. Stock 24 GiB cards do not fit."
            )
        if free < total * 0.92:
            raise ValueError(f"GPU {index} is busy. No processes were stopped.")
        if "RTX 4090" not in name:
            print(
                "Warning: untested SM89 GPU, verify performance and correctness on your workload."
            )


def doctor(cfg):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise ValueError("Expected a Linux x86_64 host with a local Docker Engine")
    run("docker", "version", "--format", "Docker {{.Server.Version}}")
    run("docker", "compose", "version")
    ids = [cfg["DGQ_GPU0"], cfg["DGQ_GPU1"]]
    report = run(
        "nvidia-smi",
        "--query-gpu=index,name,compute_cap,memory.total,memory.free,driver_version",
        "--format=csv,noheader,nounits",
        capture=True,
    )
    validate_gpus(report, ids)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", int(cfg["DGQ_PORT"])))
    ensure_image()
    run(
        "docker",
        "run",
        "--rm",
        "--network=none",
        "--pull=never",
        "--gpus",
        '"device=' + ",".join(ids) + '"',
        "-e",
        "CUDA_DEVICE_ORDER=PCI_BUS_ID",
        "--entrypoint",
        "python3",
        IMAGE,
        "-B",
        "-c",
        PROBE,
    )
    print("Device and container checks passed", flush=True)


def build():
    ensure_image()
    run("docker", "build", "--network=none", "--tag", "dgqwen4:sm89", ".")
    run(
        "docker",
        "run",
        "--rm",
        "--network=none",
        "--pull=never",
        "--entrypoint",
        "python3",
        "dgqwen4:sm89",
        "-B",
        "/build/install.py",
        "check",
    )


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def smoke(cfg):
    origin = "http://127.0.0.1:" + cfg["DGQ_PORT"] + "/v1"
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    try:
        with client.open(origin + "/models", timeout=15):
            raise RuntimeError("The endpoint accepted a request without a key")
    except urllib.error.HTTPError as error:
        error.close()
        if error.code not in (401, 403):
            raise
    key = KEY.read_text(encoding="ascii").strip()
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    request = urllib.request.Request(origin + "/models", headers=headers)
    with client.open(request, timeout=15) as response:
        names = [entry["id"] for entry in json.load(response)["data"]]
    if cfg["DGQ_MODEL"] not in names:
        raise RuntimeError("Unexpected served model name")
    payload = {
        "model": cfg["DGQ_MODEL"],
        "messages": [
            {
                "role": "user",
                "content": "Сколько будет два плюс два? Ответь одной цифрой.",
            }
        ],
        "max_tokens": 32,
        "temperature": 0,
        "chat_template_kwargs": {"reasoning_effort": "off"},
    }
    request = urllib.request.Request(
        origin + "/chat/completions", json.dumps(payload).encode(), headers
    )
    with client.open(request, timeout=180) as response:
        choice = json.load(response)["choices"][0]
    if not (choice["message"].get("content") or "").strip():
        raise RuntimeError("Empty smoke response")
    print(f"OK: {origin}  model={cfg['DGQ_MODEL']}  key=.local/api_key")
    print("Smoke:", choice["message"]["content"].strip()[:100])


def launch(cfg, stock):
    if compose(cfg, stock, "ps", "-aq", capture=True):
        raise RuntimeError(
            "Project already exists. Use smoke, logs or down before switching profiles."
        )
    doctor(cfg)
    if not stock:
        build()
    prepare()
    compose(cfg, stock, "config", "--quiet")
    compose(
        cfg,
        stock,
        "up",
        "-d",
        "--no-build",
        "--pull",
        "never",
        "--wait",
        "--wait-timeout",
        "1800",
    )
    smoke(cfg)


@contextlib.contextmanager
def lock():
    import fcntl

    KEY.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with (KEY.parent / "launch.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another deployment operation is running") from None
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("doctor", "build", "verify", "smoke", "logs", "down"):
        commands.add_parser(name)
    commands.add_parser("prepare").add_argument(
        "--offline", action="store_true", help="Use files already in data/cache"
    )
    commands.add_parser("up").add_argument(
        "--stock", action="store_true", help="Same weights and unpatched server"
    )
    args = parser.parse_args()
    cfg = settings()
    if args.action == "smoke":
        smoke(cfg)
    elif args.action == "doctor":
        doctor(cfg)
    elif args.action == "logs":
        compose(cfg, False, "logs", "--tail", "150", "-f", "qwen")
    elif args.action == "verify":
        weights.verify(MODEL)
    elif args.action == "build":
        build()
    else:
        with lock():
            if args.action == "prepare":
                prepare(args.offline)
            elif args.action == "up":
                launch(cfg, args.stock)
            elif args.action == "down":
                compose(cfg, False, "down")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, sp.CalledProcessError) as error:
        sys.exit(f"dgqwen4: {error}")
