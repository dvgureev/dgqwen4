"""CPU-only tests for the deployment. Never start a container or download a model."""

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import qwen
import weights


def shard(items, metadata=False):
    data = {"__metadata__": {}} if metadata else {}
    payload = b""
    for name, value in items:
        data[name] = {
            "dtype": "U8",
            "shape": [len(value)],
            "data_offsets": [len(payload), len(payload) + len(value)],
        }
        payload += value
    raw = json.dumps(data, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    return len(raw).to_bytes(8, "little") + raw + payload


def checksum(blob):
    return {"size": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.base = shard([("head", b"full"), ("mtp.0", b"old")])
        self.donor = shard([("mtp.0", b"new"), ("head", b"skip")])
        self.wanted = shard([("head", b"full"), ("mtp.0", b"new")], True)

    def test_selective_byte_transfer_with_reordered_donor(self):
        sink = io.BytesIO()
        count = weights.splice(
            io.BytesIO(self.base), io.BytesIO(self.donor), sink.write
        )
        self.assertEqual(count, 1)
        self.assertEqual(sink.getvalue(), self.wanted)

    def test_bad_layout(self):
        for other in (
            self.donor[:-1],
            shard([("mtp.0", b"x")]),
            shard([("mtp.1", b"old")]),
        ):
            with self.assertRaises(ValueError):
                weights.splice(
                    io.BytesIO(self.base), io.BytesIO(other), io.BytesIO().write
                )

    def test_prepare_verify_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            cache, dest = path / "cache", path / "ready"
            for name, data in [("base", self.base), ("donor", self.donor)]:
                (cache / name).mkdir(parents=True)
                (cache / name / "part").write_bytes(data)
            (cache / "base/config").write_bytes(b"cfg")
            spec = dict(
                checksum(self.base),
                donor=checksum(self.donor),
                output=checksum(self.wanted),
            )
            lock = {"files": {"part": spec, "config": checksum(b"cfg")}}
            with patch.object(weights, "LOCK", lock):
                (cache / "donor/part").write_bytes(self.donor[:-1] + b"!")
                with self.assertRaises(ValueError):
                    weights.assemble(cache, dest)
                self.assertFalse(dest.exists())
                (cache / "donor/part").write_bytes(self.donor)
                weights.assemble(cache, dest)
                weights.assemble(cache, dest)
                self.assertEqual((dest / "part").read_bytes(), self.wanted)
                self.assertEqual((cache / "base/part").read_bytes(), self.base)
                (dest / "extra.py").write_text("pass", encoding="utf-8")
                with self.assertRaises(ValueError):
                    weights.verify(dest)
                (dest / "extra.py").unlink()
                (dest / "part").write_bytes(self.base)
                with self.assertRaises(ValueError):
                    weights.assemble(cache, dest)


class LaunchTests(unittest.TestCase):
    def test_input_validation(self):
        for var, value in (
            ("DGQ_GPU0", "1"),
            ("DGQ_PORT", "65536"),
            ("DGQ_GPU1", "all"),
            ("DGQ_MODEL", "--bad"),
        ):
            with (
                patch.dict(qwen.os.environ, {var: value}, clear=True),
                self.assertRaises(ValueError),
            ):
                qwen.settings()

    def test_gpu_check(self):
        line = "{}, NVIDIA GeForce RTX 4090, 8.9, 49140, 48100, 595.0"
        report = line.format(0) + "\n" + line.format(1)
        qwen.validate_gpus(report, ("0", "1"))
        for bad in (
            line.format(0),
            report.replace("49140", "24576"),
            report.replace("8.9", "8.6"),
            report.replace("48100", "100"),
        ):
            with self.assertRaises(ValueError):
                qwen.validate_gpus(bad, ("0", "1"))

    def test_start_sequence(self):
        for stock in (False, True):
            with (
                patch.object(qwen, "compose", return_value="") as compose,
                patch.object(qwen, "doctor") as doctor,
                patch.object(qwen, "build") as build,
                patch.object(qwen, "prepare") as prepare,
                patch.object(qwen, "smoke") as smoke,
            ):
                qwen.launch(qwen.DEFAULTS, stock)
                self.assertEqual(build.call_count, int(not stock))
                for action in (doctor, prepare, smoke):
                    action.assert_called_once()
                self.assertEqual(compose.call_args.args[1:3], (stock, "up"))
                self.assertIn("--wait", compose.call_args.args)

    def test_refuse_to_replace_other_instance(self):
        with (
            patch.object(qwen, "compose", return_value="running"),
            patch.object(qwen, "doctor") as check,
        ):
            with self.assertRaises(RuntimeError):
                qwen.launch(qwen.DEFAULTS, False)
            check.assert_not_called()

    def test_dependencies(self):
        root = qwen.ROOT
        lock = json.loads((root / "engine.lock.json").read_bytes())
        self.assertIn("FROM " + lock["image"], (root / "Dockerfile").read_text())
        self.assertIn(
            "image: " + lock["image"], (root / "compose.stock.yaml").read_text()
        )
        self.assertEqual(len(lock["files"]), 12)
        for key, folder in (("modules", "engine"), ("kernels", "kernels")):
            for name, sha in lock[key].items():
                data = (root / folder / name).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), sha, name)
        for name, item in lock["files"].items():
            diff = (root / "patches" / item["patch"]).read_text(encoding="utf-8")
            self.assertTrue(diff.startswith(f"--- a/{name}\n+++ b/{name}\n"))
            self.assertNotEqual(item["before"], item["after"])
        files = weights.LOCK["files"]
        self.assertEqual(sum(f.endswith(".safetensors") for f in files), 33)
        self.assertEqual(sum("donor" in f for f in files.values()), 3)
        for profile in ("compose.yaml", "compose.stock.yaml"):
            data = (root / profile).read_text(encoding="utf-8")
            self.assertIn("127.0.0.1:", data)
            self.assertIn("read_only: true", data)
            self.assertIn("create_host_path: false", data)
            self.assertNotIn("NVIDIA_DISABLE_REQUIRE", data)
            self.assertNotIn("network_mode: host", data)
