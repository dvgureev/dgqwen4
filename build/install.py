"""Apply a single verified patch set. Run inside the disposable Docker build only."""

import argparse
import ctypes
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ENGINE = Path("/opt/dgqwen4")
LIBRARIES = {
    "exact": ("bytes_per_group", "pack_bf16", "add_bf16"),
    "q4lt": ("q4_plan", "q4_info", "q4_mm", "q4_release"),
    "columns": ("q4_column_rows", "q4_columns"),
    "columns4": ("q4_column_rows", "q4_columns"),
    "bfpack": ("counts", "prepare", "apply", "apply5"),
    "qsaexact": ("select512",),
    "mailbox": ("mailbox_map", "mailbox_unmap", "mailbox_capacity", "mailbox_sum"),
    "gather": ("mailbox_map", "mailbox_unmap", "join_launch"),
    "score_join": ("mailbox_map", "mailbox_unmap", "join_scores"),
}


def verify(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}. Check the image digest and checkout.")
    if path.suffix == ".py":
        compile(data, str(path), "exec")


def patch_file(path, patch, spec):
    verify(path, spec["before"])
    # Restore the space omitted on blank context lines in this repository.
    diff = b"".join(line if line != b"\n" else b" \n"
                    for line in patch.read_bytes().splitlines(keepends=True))
    subprocess.run(["patch", "--batch", "--forward", "--fuzz=0", str(path)],
                   input=diff, check=True)
    verify(path, spec["after"])
    for cache in (path.parent / "__pycache__").glob(path.stem + ".*.pyc"):
        cache.unlink()


def verify_libraries():
    for name, symbols in LIBRARIES.items():
        path = ENGINE / f"lib{name}.so"
        lib = ctypes.CDLL(str(path))
        for symbol in symbols:
            getattr(lib, symbol)
        if name in ("columns", "columns4"):
            if lib.q4_column_rows() != (5 if name == "columns" else 4):
                raise ValueError(f"Wrong row specialization for {name}")
        if name == "exact" and lib.bytes_per_group() != 196:
            raise ValueError("Wrong packed reduction format")
        if name == "mailbox" and lib.mailbox_capacity() != 2048 * 24 // 3:
            raise ValueError("Wrong TP mailbox capacity")
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["apply", "check"])
    apply = parser.parse_args().action == "apply"
    lock = json.loads((HERE / "engine.lock.json").read_bytes())
    for folder, section in [(ENGINE, "modules"), (Path("/lab"), "kernels")]:
        for name, digest in lock[section].items():
            verify(folder / name, digest)
    packages = Path(importlib.util.find_spec("vllm").origin).resolve().parents[1]
    for name, spec in lock["files"].items():
        path = (packages / name).resolve()
        path.relative_to(packages / "vllm")
        verify(path, spec["before" if apply else "after"])
    if apply:
        for name, spec in lock["files"].items():
            patch_file(packages / name, HERE / "patches" / spec["patch"], spec)
    else:
        verify_libraries()
    print("Verified", len(lock["modules"]), "modules and", len(lock["files"]), "vLLM files")


if __name__ == "__main__":
    main()
