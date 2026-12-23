"""Command-line entry point for the Legacy-Data RAG Copilot.

M0 exposes only ``--version``. Commands such as ``ingest``, ``ask``, and
``eval`` arrive in later milestones.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from copilot import __version__


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="copilot",
        description="Legacy-Data RAG Copilot (M0 scaffold).",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="print the package version and exit",
    )
    args = parser.parse_args(argv)
    if args.version:
        print(f"copilot {__version__}")
        return 0
    parser.print_help()
    return 0
