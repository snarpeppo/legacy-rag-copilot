"""Command-line entry point for the Legacy-Data RAG Copilot."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from copilot import __version__
from copilot.config import Settings
from copilot.ingest.pipeline import ingest
from copilot.llm.agent import answer as answer_question
from copilot.llm.client import LLMClient, ProviderError
from copilot.store.db import connect, init_db
from copilot.store.retrieval import (
    NO_VECTORS_MESSAGE,
    RetrievalError,
    embed_chunks,
    vector_count,
)
from copilot.store.tools import search_docs_tool


def _run_embed() -> int:
    settings = Settings()
    init_db(settings.database_path)
    conn = connect(settings.database_path)
    try:
        with LLMClient(settings) as client:
            stats = embed_chunks(conn, client, model=settings.embedding_model)
    except (ValueError, ProviderError, RetrievalError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    finally:
        conn.close()
    print(json.dumps(asdict(stats), separators=(",", ":")))
    return 0


def _run_search(query: str, k: int) -> int:
    settings = Settings()
    init_db(settings.database_path)
    conn = connect(settings.database_path)
    try:
        if vector_count(conn) == 0:
            print(NO_VECTORS_MESSAGE, file=sys.stderr)
            return 1
        with LLMClient(settings) as client:
            result = search_docs_tool(conn, client, query, k=k)
    except (ValueError, ProviderError, RetrievalError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    finally:
        conn.close()
    print(json.dumps(result, separators=(",", ":")))
    return 0


def _run_ask(question: str) -> int:
    settings = Settings()
    init_db(settings.database_path)
    conn = connect(settings.database_path)
    try:
        with LLMClient(settings) as client:
            result = answer_question(question, conn=conn, client=client)
    except (ValueError, ProviderError, RetrievalError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    finally:
        conn.close()
    print(
        json.dumps(result.public_dict(), separators=(",", ":"), ensure_ascii=False)
    )
    return 0


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _load_eval_module() -> Any:
    """Import the repository-level ``evals`` package regardless of cwd."""
    from copilot.paths import repo_root

    root = str(repo_root())
    if root not in sys.path:
        sys.path.insert(0, root)
    from evals import run as eval_run

    return eval_run


def _run_eval(args: argparse.Namespace) -> int:
    eval_run = _load_eval_module()
    file_path = Path(args.file)
    out_path = Path(args.out)
    try:
        rows = eval_run.load_golden(file_path)
        if args.limit is not None:
            rows = rows[: args.limit]

        settings = Settings()
        init_db(settings.database_path)
        conn = connect(settings.database_path)
        try:
            if args.offline:
                stored = eval_run.load_results(out_path)
                if args.limit is not None:
                    allowed = {row["id"] for row in rows}
                    stored_rows = stored.get("rows")
                    if isinstance(stored_rows, list):
                        stored = {
                            **stored,
                            "rows": [
                                item
                                for item in stored_rows
                                if isinstance(item, dict) and item.get("id") in allowed
                            ],
                        }
                report = eval_run.evaluate_offline(
                    rows,
                    stored,
                    conn=conn,
                    golden_path=file_path,
                )
            else:
                with LLMClient(settings) as client:
                    report = eval_run.evaluate(
                        rows,
                        conn=conn,
                        client=client,
                        judge_client=client,
                        live=True,
                        use_judge=not args.no_judge,
                        cache_path=None,
                        golden_path=file_path,
                    )
                eval_run.write_report(report, out_path)
        finally:
            conn.close()
    except (
        ValueError,
        OSError,
        ProviderError,
        RetrievalError,
        sqlite3.Error,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    summary = {
        "passed": report.passed,
        "mode": report.meta.get("mode"),
        "rows": len(report.rows),
        "metrics": report.metrics,
        "gates": report.gates,
    }
    print(json.dumps(summary, separators=(",", ":"), ensure_ascii=False))
    return 0 if report.passed else 1


def _run_usage() -> int:
    settings = Settings()
    try:
        with LLMClient(settings) as client:
            usage = client.get_usage()
    except (ValueError, ProviderError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(usage, separators=(",", ":")))
    return 0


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

    subparsers.add_parser(
        "embed",
        help="embed stored document chunks with the live embedding API",
    )

    search_parser = subparsers.add_parser(
        "search",
        help="search document chunks with the live embedding API",
    )
    search_parser.add_argument("query", help="search query text")
    search_parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="number of hits to return (default: 5)",
    )

    ask_parser = subparsers.add_parser(
        "ask",
        help="answer a question with citations and abstention",
    )
    ask_parser.add_argument("question", help="question text")

    eval_parser = subparsers.add_parser(
        "eval",
        help="run the golden evaluation harness",
    )
    eval_parser.add_argument(
        "--file",
        default="evals/golden.dev.jsonl",
        help="golden JSONL file (default: evals/golden.dev.jsonl)",
    )
    eval_parser.add_argument(
        "--out",
        default="evals/results/latest.json",
        help="results JSON path for live output or offline input (default: evals/results/latest.json)",
    )
    eval_parser.add_argument(
        "--offline",
        action="store_true",
        help="recompute checks, metrics and gates from a stored results file",
    )
    eval_parser.add_argument(
        "--no-judge",
        action="store_true",
        help="skip the LLM judge for procedure rows",
    )
    eval_parser.add_argument(
        "--limit",
        type=_positive_int,
        default=None,
        help="evaluate only the first N golden rows",
    )

    subparsers.add_parser(
        "usage",
        help="show provider usage meters",
    )

    args = parser.parse_args(argv)
    if args.version:
        print(f"copilot {__version__}")
        return 0
    if args.command == "ingest":
        report = ingest(args.seed, Settings())
        print(json.dumps(report.model_dump(), separators=(",", ":")))
        return 0
    if args.command == "embed":
        return _run_embed()
    if args.command == "search":
        return _run_search(args.query, args.k)
    if args.command == "ask":
        return _run_ask(args.question)
    if args.command == "eval":
        return _run_eval(args)
    if args.command == "usage":
        return _run_usage()
    parser.print_help()
    return 0
