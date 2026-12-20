"""Measure the local API, compare two CSV files or replay archived results."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import qwen

from . import agent, contexts, report
from .client import Client


def collect(client, suite, sizes, path):
    if suite == "decode":
        stream = contexts.rates(client, sizes)
    elif suite == "agent":
        stream = agent.agent(client, sizes)
    else:
        stream = agent.large_suite(client, suite, sizes)
    total = sum(1 for _ in report.expected(suite, sizes))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=report.FIELDS, lineterminator="\n")
        writer.writeheader()
        for i, record in enumerate(stream, 1):
            writer.writerow(report.flatten(suite, record))
            output.flush()
            if i == 1 or i % 12 == 0 or i == total:
                print(f"{suite}: {i}/{total}", flush=True)
    if len(report.load(path)) != total:
        raise ValueError("Incomplete run")
    print("Saved", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    run = subs.add_parser(
        "run", help="Send synthetic requests to the local Compose service"
    )
    run.add_argument("suite", choices=report.SUITES)
    run.add_argument("out", type=Path)
    run.add_argument(
        "--sizes", nargs="+", type=int, choices=report.SIZES, default=report.SIZES
    )
    compare = subs.add_parser("compare")
    compare.add_argument("before", type=Path)
    compare.add_argument("after", type=Path)
    reference = subs.add_parser(
        "report", help="Recompute archived results without a GPU"
    )
    reference.add_argument("--third-gpu", action="store_true")
    args = parser.parse_args()
    if args.action == "run":
        if len(set(args.sizes)) != len(args.sizes):
            parser.error("Choose each size once")
        cfg = qwen.settings()
        c = Client(
            cfg["DGQ_PORT"],
            cfg["DGQ_MODEL"],
            qwen.KEY.read_text(encoding="ascii").strip(),
        )
        collect(c, args.suite, args.sizes, args.out)
    else:
        if args.action == "report":
            pair = ("two", "three") if args.third_gpu else ("stock", "fast")
            before, after = [report.DATA / (label + ".csv") for label in pair]
        else:
            before, after = args.before, args.after
        report.summarize(report.load(before), report.load(after))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        sys.exit(f"benchmarks: {exc}")
