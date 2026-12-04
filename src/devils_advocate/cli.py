"""Command-line interface."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import TextIO

from . import demo
from .errors import DeclinedError, DevilsAdvocateError
from .llm import LLM, AnthropicLLM
from .pipeline import run
from .render import to_json, to_jsonl, to_markdown


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="devils-advocate",
        description="Two agents argue both sides of your decision; a judge scores the arguments.",
    )
    p.add_argument("decision", nargs="?", help="the decision (default: stdin)")
    p.add_argument("-c", "--context", help="relevant facts about your situation")
    p.add_argument(
        "--options",
        nargs=2,
        metavar=("A", "B"),
        help="name the two options instead of inferring them",
    )
    p.add_argument("-r", "--rounds", type=int, default=2, help="debate rounds, 1-5 (default 2)")
    p.add_argument(
        "--judge-passes",
        type=int,
        choices=[1, 2],
        default=2,
        help="2 (default) scores twice with the sides swapped, to cancel order bias",
    )
    p.add_argument("-f", "--format", choices=["md", "json"], default="md")
    p.add_argument("--log", type=Path, help="also write a JSONL event log here")
    p.add_argument("--model", help="Anthropic model id (default: $DEVILS_ADVOCATE_MODEL)")
    p.add_argument("--demo", action="store_true", help="scripted run; no API key or network")
    return p


def main(
    argv: list[str] | None = None,
    *,
    llm: LLM | None = None,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> int:
    args = _parser().parse_args(argv)
    stdin, stdout = stdin or sys.stdin, stdout or sys.stdout

    if args.demo:
        llm, decision, context, options = demo.DemoLLM(), demo.DECISION, None, None
    else:
        decision = args.decision if args.decision is not None else stdin.read()
        context, options = args.context, tuple(args.options) if args.options else None
        if not decision.strip():
            print("error: no decision given", file=sys.stderr)
            return 2
        if llm is None:
            if not os.environ.get("ANTHROPIC_API_KEY"):
                print("error: set ANTHROPIC_API_KEY (or try --demo)", file=sys.stderr)
                return 2
            llm = AnthropicLLM(model=args.model)

    try:
        result = run(
            llm,
            decision,
            context=context,
            options=options,
            rounds=args.rounds,
            judge_passes=args.judge_passes,
        )
    except DeclinedError as exc:
        print(exc, file=sys.stderr)
        return 3
    except (DevilsAdvocateError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    stdout.write(to_json(result) if args.format == "json" else to_markdown(result))
    if args.log:
        try:
            args.log.write_text(to_jsonl(result), encoding="utf-8")
        except OSError as exc:
            print(f"error: cannot write {args.log}: {exc}", file=sys.stderr)
            return 2
    return 0
