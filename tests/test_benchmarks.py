"""Lock the reference measurements and verify the streaming and tool client on CPU."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks import agent, contexts, report
from benchmarks.__main__ import collect
from benchmarks.client import stream


class Fake:
    """Respond to the known first synthetic project without executing any model code."""

    def fresh(self):
        pass

    def tokenize(self, **kwargs):
        return range(60000)

    def chat(self, messages, **kwargs):
        if kwargs["tools"]:
            raise AssertionError("Unexpected tool")
        return {
            "wall": 2.0,
            "ttft": 0.1,
            "prompt": 60000,
            "gen": 512,
            "cjk": 0,
            "visible": 10,
        }, {"content": "test"}


class Conversation:
    def __init__(self):
        self.counter = 0

    def chat(self, messages, **kwargs):
        step = self.counter
        self.counter += 1
        if kwargs["parallel_tool_calls"] or kwargs["seed"] != 123 + step:
            raise AssertionError("unexpected sampling settings")
        if step >= 1 and messages[-1]["role"] != "tool":
            raise AssertionError("missing tool response")
        test = "tests/test_accept.py"
        if step == 1:
            self.path = messages[-1]["content"].split()[1].replace(".", "/") + ".py"
        path = test if step in (0, 3) else self.path
        args = {"path": path}
        if step == 2:
            args.update(old="    return age > 18", new="    return age >= 18")
        row = dict(cjk=0, wall=0.1, ttft=0.05, prompt=60000, gen=20)
        if step == 4:
            return dict(row, finish="stop"), dict(
                role="assistant", content="Готово 58271"
            )
        name = ["read_file", "read_file", "replace_line", "run_tests"][step]
        tool = dict(id=str(step), function=dict(name=name, arguments=json.dumps(args)))
        return dict(row, finish="tool_calls"), dict(
            role="assistant", content="", tool_calls=[tool]
        )


class TestClient(unittest.TestCase):
    def test_fragmented_call_and_thinking(self):
        def event(delta, finish=None):
            data = {"choices": [{"delta": delta, "finish_reason": finish}]}
            return b"data: " + json.dumps(data).encode()

        lines = [
            event({"role": "assistant"}),
            event({"reasoning_content": "think"}),
            event(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "a",
                            "function": {"name": "read_", "arguments": "{"},
                        }
                    ]
                }
            ),
            event(
                {
                    "tool_calls": [
                        {"index": 0, "function": {"name": "file", "arguments": "}"}}
                    ]
                },
                "tool_calls",
            ),
            b'data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":9}}',
            b"data: [DONE]",
        ]
        data, msg = stream(lines, 1, iter([2, 4]).__next__)
        self.assertEqual((data["ttft"], data["wall"]), (1, 3))
        self.assertEqual(
            msg["tool_calls"][0]["function"], {"name": "read_file", "arguments": "{}"}
        )
        with self.assertRaises(RuntimeError):
            stream(lines[:-1], 1, iter([2, 4]).__next__)

    def test_five_turn_flow(self):
        result = agent.flow(
            Conversation(), 0, "sample", 60, "context", 123, serial=True
        )
        self.assertTrue(result["ok"])
        self.assertAlmostEqual(report.flatten("agent", result)["follow"], 0.4)
        self.assertEqual(len(result["rows"]), 5)

    def test_rate_schedule_and_file(self):
        self.assertEqual(len(list(contexts.schedule())), 24)
        with (
            tempfile.TemporaryDirectory() as temp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            target = Path(temp) / "decode.csv"
            collect(Fake(), "decode", [60], target)
            self.assertEqual(len(report.load(target)), 50)
            with self.assertRaises(FileExistsError):
                collect(Fake(), "decode", [60], target)
            text = target.read_text(encoding="utf-8").splitlines()
            for bad in (text[:-1], text + [text[-1]]):
                target.write_text("\n".join(bad), encoding="utf-8")
                with self.assertRaises(ValueError):
                    report.load(target)


class TestResults(unittest.TestCase):
    def test_key_results(self):
        a, b = (report.load(report.DATA / name) for name in ("stock.csv", "fast.csv"))
        pairs = report.paired(a, b)
        self.assertEqual(len(pairs), 3318)
        for mode, expected in (
            ("default", (210.38, 308.08)),
            ("off", (247.62, 357.82)),
        ):
            hot = [
                p
                for p in pairs
                if p[0]["suite"] == "decode"
                and p[0]["case"] != "primer"
                and p[0]["mode"] == mode
            ]
            self.assertEqual(len(hot), 72)
            self.assertEqual(
                tuple(round(report.rate([p[i] for p in hot]), 2) for i in range(2)),
                expected,
            )
        summary = report.agents([p for p in pairs if p[0]["suite"] == "extended"])
        self.assertEqual((summary["ok"], summary["joint"]), ((1687, 1678), 1637))
        self.assertEqual(
            tuple(round(t, 2) for t in summary["wall"]), (3567.68, 2123.37)
        )
        with self.assertRaises(ValueError):
            report.paired(a, {})

    def test_experimental_pair(self):
        a, b = (report.load(report.DATA / name) for name in ("two.csv", "three.csv"))
        pairs = report.paired(a, b)
        self.assertEqual(len(pairs), 294)
        self.assertEqual(
            report.agents([p for p in pairs if p[0]["suite"] == "agent"])["ok"],
            (141, 141),
        )
