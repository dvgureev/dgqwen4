"""Pair by workload identity. A primer is never included in the decode rate."""

from __future__ import annotations

import csv
import math
import statistics
from pathlib import Path

from . import agent
from .contexts import CASES

FIELDS = "suite,mode,size,case,run,seed,prompt,gen,wall,ttft,ok,steps,multiple,follow,drafts,accepted,hits,cjk,visible".split(
    ","
)
SUITES = ("decode", "agent", "confirm", "extended", "confirm-serial", "serial")
SIZES = (60, 80, 100)
DATA = Path(__file__).with_name("data")


def flatten(suite, result):
    if suite == "decode":
        row = dict(steps=1, multiple=0, follow=0, **result)
    else:
        steps = result["rows"]
        row = dict(
            mode="default",
            size=result["size"],
            case="tool",
            run=result["run"],
            seed=result["seed_base"],
            prompt=steps[0]["prompt"],
            gen=sum(s["gen"] for s in steps),
            wall=result["wall"],
            ttft=steps[0]["ttft"],
            ok=result["ok"],
            steps=len(steps),
            multiple=int(steps[0]["call_count"] > 1),
            follow=sum(s["wall"] for s in steps[1:]),
            cjk=sum(s["cjk"] for s in steps),
        )
    row.update(suite=suite, ok=int(row["ok"]))
    return {f: row.get(f, "") for f in FIELDS}


def identity(r):
    return tuple(r[k] for k in FIELDS[:6])


def parse(r):
    if None in r or None in r.values():
        raise ValueError("Malformed CSV row")
    r = dict(r)
    for k in FIELDS:
        if k in ("suite", "mode", "case"):
            continue
        if r[k] == "" and k in ("drafts", "accepted", "hits", "seed", "visible"):
            continue
        v = float(r[k]) if k in ("wall", "ttft", "follow") else int(r[k])
        if not math.isfinite(v) or v < 0:
            raise ValueError(f"Invalid value in {k}")
        r[k] = v
    if r["suite"] not in SUITES or r["size"] not in SIZES or r["ok"] not in (0, 1):
        raise ValueError("Unknown workload or invalid status")
    if not (0 < r["ttft"] <= r["wall"] and r["gen"] > 0):
        raise ValueError("Missing or invalid timing")
    if r["suite"] == "decode":
        if r["case"] != "primer" and (
            r["case"] not in CASES
            or r["gen"] != 512
            or r["wall"] <= r["ttft"]
            or abs(r["prompt"] - 1000 * r["size"]) >= 1500
        ):
            raise ValueError("Invalid 512-token measurement")
    elif not (
        1 <= r["steps"] <= 5
        and r["follow"] <= r["wall"]
        and r["multiple"] in (0, 1)
        and (not r["ok"] or r["steps"] == 5)
    ):
        raise ValueError("Invalid agent record")
    return r


def expected(suite, sizes):
    if suite == "decode":
        for mode in ("off", "default"):
            for size in sizes:
                yield suite, mode, size, "primer", 0, ""
                for kind, prompts in CASES.items():
                    for i in range(len(prompts)):
                        yield suite, mode, size, kind, i, 88953 + i
    elif suite == "agent":
        for size in sizes:
            for seed in agent.TRIALS:
                for i in range(len(agent.TASKS)):
                    yield suite, "default", size, "tool", i, seed
    else:
        projects = (
            agent.confirmation()
            if suite.startswith("confirm")
            else agent.schedule(suite == "serial")
        )
        for size, (_, seed, start, tasks) in projects:
            if size in sizes:
                for i in range(len(tasks)):
                    yield suite, "default", size, "tool", start + i, seed


def load(path):
    rows = {}
    groups = {}
    with Path(path).open(encoding="utf-8", newline="") as src:
        reader = csv.DictReader(src)
        if reader.fieldnames != FIELDS:
            raise ValueError("Unexpected columns")
        for raw in reader:
            r = parse(raw)
            k = identity(r)
            if k in rows:
                raise ValueError(f"Duplicate measurement: {k}")
            rows[k] = r
            groups.setdefault(r["suite"], set()).add(r["size"])
    if not rows or rows.keys() != {
        k for s, sizes in groups.items() for k in expected(s, sizes)
    }:
        raise ValueError(
            "Incomplete workload, check the selected context lengths and cases"
        )
    return rows


def rate(rows):
    return sum(r["gen"] - 1 for r in rows) / sum(r["wall"] - r["ttft"] for r in rows)


def paired(before, after):
    if before.keys() != after.keys():
        raise ValueError(
            "The two files contain different tasks, seeds or context lengths"
        )
    return [(v, after[k]) for k, v in before.items()]


def agents(pairs):
    wins = [(a, b) for a, b in pairs if a["ok"] and b["ok"]]
    return {
        "n": len(pairs),
        "ok": tuple(sum(pair[i]["ok"] for pair in pairs) for i in range(2)),
        "joint": len(wins),
        "wall": tuple(sum(pair[i]["wall"] for pair in wins) for i in range(2)),
        "total": tuple(sum(pair[i]["wall"] for pair in pairs) for i in range(2)),
        "multiple": tuple(sum(pair[i]["multiple"] for pair in pairs) for i in range(2)),
    }


def pct(left, right):
    return f"{(right / left - 1) * 100:+.2f}%" if left else "n/a"


def summarize(first, second):
    pairs = paired(first, second)
    decode = [(a, b) for a, b in pairs if a["suite"] == "decode"]
    if decode:
        print("Decode after first SSE fragment, tokens/s  |  cold TTFT, seconds")
        for mode in ("default", "off"):
            group = [p for p in decode if p[0]["mode"] == mode]
            for size in [*sorted({p[0]["size"] for p in group}), None]:
                sub = [p for p in group if not size or p[0]["size"] == size]
                hot = [p for p in sub if p[0]["case"] != "primer"]
                cold = [p for p in sub if p[0]["case"] == "primer"]
                a, b = [rate([p[i] for p in hot]) for i in range(2)]
                title = str(size) + "k" if size else "all"
                suffix = ""
                if size:
                    x, y = cold[0]
                    suffix = f"  |  {x['ttft']:.3f} -> {y['ttft']:.3f}"
                print(
                    f"{mode:7} {title:4} n={len(hot):2}  {a:.2f} -> {b:.2f}  {pct(a, b)}{suffix}"
                )
                if size is None:
                    med = [
                        statistics.median(p[i]["ttft"] for p in hot) for i in range(2)
                    ]
                    print(
                        f"  warm median TTFT: {1000 * med[0]:.1f} -> {1000 * med[1]:.1f} ms"
                    )
    for suite in SUITES[1:]:
        subset = [p for p in pairs if p[0]["suite"] == suite]
        if subset:
            d = agents(subset)
            t, u = d["wall"]
            print(
                f"{suite} n={d['n']}, success {d['ok'][0]} -> {d['ok'][1]}, "
                f"multiple first calls {d['multiple'][0]} -> {d['multiple'][1]}"
            )
            print(
                f"  API seconds, all: {d['total'][0]:.2f} -> {d['total'][1]:.2f}, "
                f"both passed ({d['joint']}): {t:.2f} -> {u:.2f} {pct(t, u)}"
            )
