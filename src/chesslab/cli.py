"""Command line entry points for creating, grading, and comparing evaluation runs."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import chess

from . import __version__
from .core import (
    DataError, MODES, dataset_hash, evaluate, expected, generate, parse_board,
    prompt, read_jsonl, validate_cases, write_jsonl,
)
from .report import export_csv, export_html, load_runs


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="chesslab", description=__doc__)
    parser.add_argument("--version", action="version", version=f"ChessLab {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="Generate separate public cases, private answer key, and manifest")
    g.add_argument("--out", required=True, type=Path, help="New output directory")
    g.add_argument("--seed", type=int, default=20261227)
    g.add_argument("--states", type=int, default=16, help="Random legal state continuations, plus five special fixtures")
    g.add_argument("--mates", type=int, default=12)
    g.add_argument("--plies", type=int, nargs="+", default=[8, 16, 24, 40])

    v = sub.add_parser("validate", help="Validate case schema, legality and IDs")
    v.add_argument("cases")

    p = sub.add_parser("prompts", help="Export answer-free prompts as JSONL")
    p.add_argument("cases")
    p.add_argument("--out", required=True)

    s = sub.add_parser("baseline", help="Produce reference/heuristic answers locally; not model inference")
    s.add_argument("cases")
    s.add_argument("--strategy", choices=["oracle", "first-legal"], default="oracle")
    s.add_argument("--out", required=True)

    e = sub.add_parser("grade", help="Grade predictions (missing = incorrect; duplicate/unknown IDs rejected)")
    e.add_argument("cases")
    e.add_argument("predictions")
    e.add_argument("--model", required=True)
    e.add_argument("--mode", choices=MODES, required=True, help="Evaluator-declared model tool policy or oracle")
    e.add_argument("--out", required=True, type=Path)
    e.add_argument("--reveal", action="store_true", help="Include accepted answers and raw responses (keep private for holdout sets)")

    l = sub.add_parser("leaderboard", help="Compare runs with exact case-set hashes, separated by access mode")
    l.add_argument("runs", nargs="+")
    l.add_argument("--out", type=Path, required=True, help=".csv or .html")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "generate":
            cases = generate(args.seed, args.states, args.mates, args.plies)
            args.out.mkdir(parents=True, exist_ok=False)
            write_jsonl(args.out / "cases.jsonl", cases)
            write_jsonl(args.out / "answer_key.jsonl", ({"id": case["id"], "accepted_answers": expected(case)} for case in cases))
            save_json(args.out / "manifest.json", {
                "schema": "chesslab-manifest-v1", "seed": args.seed, "python_chess_version": chess.__version__,
                "chesslab_version": __version__, "dataset_sha256": dataset_hash(cases),
                "cases": len(cases), "categories": dict(sorted(Counter(c["category"] for c in cases).items())),
                "generator": {"states": args.states, "mates": args.mates, "plies": args.plies, "special_state_fixtures": 5},
                "provenance": "Original generated or constructed positions; no game database, private data or model inference",
                "warning": "Do not expose answer_key.jsonl, baseline outputs or oracle tools to scored tool-free models.",
            })
            print(f"Generated {len(cases)} validated cases | {dataset_hash(cases)}")
        elif args.cmd == "validate":
            cases = read_jsonl(args.cases)
            validate_cases(cases)
            print(f"Validated {len(cases)} cases | {dataset_hash(cases)}")
        elif args.cmd == "prompts":
            cases = read_jsonl(args.cases)
            validate_cases(cases)
            write_jsonl(args.out, ({"id": c["id"], "prompt": prompt(c)} for c in cases))
            print(f"Wrote {len(cases)} answer-free prompts")
        elif args.cmd == "baseline":
            cases = read_jsonl(args.cases)
            validate_cases(cases)
            rows = []
            for case in cases:
                if args.strategy == "oracle":
                    answer = expected(case)[0]
                elif case["task"] == "mate":
                    answer = sorted(m.uci() for m in parse_board(case["start_fen"]).legal_moves)[0]
                else:
                    answer = case["start_fen"]  # deliberately no state tracking
                rows.append({"id": case["id"], "answer": answer})
            write_jsonl(args.out, rows)
            print(f"Wrote {len(rows)} {args.strategy} baseline answers; grade with --mode oracle")
        elif args.cmd == "grade":
            run = evaluate(read_jsonl(args.cases), read_jsonl(args.predictions), args.model, args.mode, args.reveal)
            save_json(args.out, run)
            print(f"{run['model']} ({run['mode']}): {run['passed']}/{run['total']} = {run['accuracy']:.1%}; attempted {run['attempted']}/{run['total']}")
            for category, group in run["by_category"].items():
                print(f"  {category:24s} {group['passed']}/{group['total']}")
        elif args.cmd == "leaderboard":
            runs = load_runs(args.runs)
            if args.out.suffix.lower() == ".csv":
                export_csv(runs, args.out)
            elif args.out.suffix.lower() == ".html":
                export_html(runs, args.out)
            else:
                raise DataError("Choose a .csv or .html output")
            for run in runs:
                print(f"{run['mode']:14s} {run['model']:30s} {run['passed']:4d}/{run['total']:<4d} {run['accuracy']:.1%}")
        return 0
    except (DataError, ValueError, OSError, KeyError, TypeError) as exc:
        print(f"chesslab: {exc}", file=sys.stderr)
        return 2
