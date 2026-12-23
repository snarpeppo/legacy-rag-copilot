"""Command-line entry point for the Legacy-Data RAG Copilot."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from copilot import __version__
from copilot.config import Settings
from copilot.ingest.pipeline import ingest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="copilot",
        description="Legacy-Data RAG Copilot.",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="print the package version and exit",
    )
    subparsers = parser.add_subparsers(dest="command")

    ingest_parser = subparsers.add_parser(
        "ingest",
        help="generate the dataset, normalise it and load SQLite",
    )
    ingest_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="dataset seed (default: 42)",
    )

    args = parser.parse_args(argv)
    if args.version:
        print(f"copilot {__version__}")
        return 0
    if args.command == "ingest":
        report = ingest(args.seed, Settings())
        print(json.dumps(report.model_dump(), separators=(",", ":")))
        return 0
    parser.print_help()
    return 0
