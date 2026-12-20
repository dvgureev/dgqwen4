"""Fetch pinned files and replace only mtp.* byte ranges. Python 3.10+, no GPU."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCK = json.loads((ROOT / "model.lock.json").read_bytes())
BLOCK = 4 << 20
GiB = 1 << 30


def checked(path, expected):
    if (
        not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != expected["size"]
    ):
        raise ValueError(f"Missing, linked or unexpected file size: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while buf := stream.read(BLOCK):
            digest.update(buf)
    if digest.hexdigest() != expected["sha256"]:
        raise ValueError(
            f"SHA-256 mismatch: {path}. Check the revision or re-download that file."
        )


def fetch(cache):
    # Runs only inside the pinned, unmodified Docker image.
    from huggingface_hub import snapshot_download

    for key in ("base", "donor"):
        source = LOCK[key]
        files = [
            n for n, spec in LOCK["files"].items() if key == "base" or "donor" in spec
        ]
        print(
            f"Downloading {len(files)} files from {source['repo']} @ {source['revision']}",
            flush=True,
        )
        snapshot_download(
            repo_id=source["repo"],
            revision=source["revision"],
            allow_patterns=files,
            local_dir=cache / key,
            max_workers=3,
        )


def header(stream):
    n = int.from_bytes(stream.read(8), "little")
    if n < 2 or n > 16 << 20 or n % 8:
        raise ValueError("Invalid safetensors header size")
    raw = stream.read(n)
    data = json.loads(raw)
    data.pop("__metadata__", None)
    end = 0
    for tensor in sorted(data.values(), key=lambda t: t["data_offsets"][0]):
        start, stop = tensor["data_offsets"]
        if start != end or stop <= start:
            raise ValueError("Safetensors offsets are not contiguous")
        end = stop
    if stream.seek(0, os.SEEK_END) != 8 + n + end:
        raise ValueError("Safetensors size mismatch")
    return raw, data, n + 8


def splice(base, donor, write):
    """Emit the exact reference shard. No decoding or conversion of FP8/BF16."""
    raw, a, offset_a = header(base)
    _, b, offset_b = header(donor)
    names = {k for k in a if k.startswith("mtp.")}
    if not names or names != {k for k in b if k.startswith("mtp.")}:
        raise ValueError("Incompatible MTP keys")
    if not raw.startswith(b"{") or b'"__metadata__"' in raw:
        raise ValueError("Unexpected base header format")
    out = b'{"__metadata__":{},' + raw.rstrip()[1:]
    out += b" " * (-len(out) % 8)
    write(len(out).to_bytes(8, "little") + out)
    for name in sorted(a, key=lambda k: a[k]["data_offsets"][0]):
        item = a[name]
        src, offset = base, offset_a
        if name in names:
            other = b[name]
            if (item["dtype"], item["shape"]) != (other["dtype"], other["shape"]):
                raise ValueError(f"MTP dtype or shape changed: {name}")
            src, offset, item = donor, offset_b, other
        start, stop = item["data_offsets"]
        source_begin, source_end = a[name]["data_offsets"]
        remaining = stop - start
        if remaining != source_end - source_begin:
            raise ValueError(f"Tensor length mismatch: {name}")
        src.seek(offset + start)
        while remaining:
            buf = src.read(min(BLOCK, remaining))
            if not buf:
                raise ValueError(f"Truncated data: {name}")
            write(buf)
            remaining -= len(buf)
    return len(names)


def output(spec):
    return spec.get("output", spec)


def verify(model):
    """Check all served files, including code imported by --trust-remote-code."""
    paths = {
        p.relative_to(model).as_posix()
        for p in model.rglob("*")
        if p.is_symlink() or not p.is_dir()
    }
    if paths != LOCK["files"].keys():
        diff = sorted(paths ^ LOCK["files"].keys())
        raise ValueError(f"Unexpected model tree at {model}. Check {diff[:5]}")
    for name, spec in LOCK["files"].items():
        checked(model / name, output(spec))
    print(
        "Verified all model files, including the three updated MTP shards", flush=True
    )


def assemble(cache, model):
    if model.exists() or model.is_symlink():
        verify(model)
        return
    model.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=model.parent) as temp:
        stage = Path(temp) / "model"
        for name, spec in LOCK["files"].items():
            src = cache / "base" / name
            dst = stage / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if "donor" not in spec:
                if not src.is_file() or src.is_symlink():
                    raise ValueError(f"Expected a regular file: {src}")
                # Both directories belong to this installation. Never edit either in place.
                os.link(src, dst)
                continue
            other = cache / "donor" / name
            checked(src, spec)
            checked(other, spec["donor"])
            with src.open("rb") as a, other.open("rb") as b, dst.open("xb") as target:
                count = splice(a, b, target.write)
            print(f"{name}: {count} MTP tensors from the official update", flush=True)
        verify(stage)
        stage.rename(model)


def missing_bytes(cache):
    pending = 0
    for name, spec in LOCK["files"].items():
        for key in ("base", "donor"):
            if key == "donor" and key not in spec:
                continue
            path = cache / key / name
            size = spec["size"] if key == "base" else spec[key]["size"]
            if not path.is_file() or path.stat().st_size != size:
                pending += size
        if "output" in spec:
            pending += spec["output"]["size"]
    return pending


def check_space(cache):
    cache.mkdir(parents=True, exist_ok=True)
    required = missing_bytes(cache) + 2 * GiB
    if shutil.disk_usage(cache).free < required:
        raise ValueError(f"Need at least {required / GiB:.1f} GiB free under {cache}")


if __name__ == "__main__":
    fetch(Path("/cache"))
