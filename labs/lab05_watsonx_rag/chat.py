"""CLI: one-shot or thin REPL over retrieve → rerank → generate.

Run from repo root:
    uv run python -m lab05_watsonx_rag.chat "ваш вопрос"
    uv run python -m lab05_watsonx_rag.chat          # interactive loop
"""

from __future__ import annotations

import argparse
import logging
import sys

from shared.logging import setup_logging

from lab05_watsonx_rag.client import make_api_client
from lab05_watsonx_rag.config import Settings, load_settings
from lab05_watsonx_rag import generate as generate_mod
from lab05_watsonx_rag import rerank as rerank_mod
from lab05_watsonx_rag import retrieve as retrieve_mod
from lab05_watsonx_rag.types import Passage

setup_logging()
logger = logging.getLogger(__name__)


def answer_question(
    settings: Settings, question: str
) -> tuple[str, list[Passage]]:
    """Run the full RAG path for one question; return answer + passages used."""
    client = make_api_client(settings)
    retrieved = retrieve_mod.search(
        client,
        settings.vector_index_id,
        question,
        limit=settings.retrieve_top_k,
    )
    ranked = rerank_mod.rerank(
        client,
        settings.rerank_model_id,
        question,
        retrieved,
        top_n=settings.rerank_top_n,
        truncate_input_tokens=settings.rerank_truncate_input_tokens,
    )
    # If rerank returns nothing (edge case), fall back to retrieve order.
    passages = ranked or retrieved[: settings.rerank_top_n]
    # Final summary generation
    text = generate_mod.generate(
        client,
        settings.chat_model_id,
        question,
        passages,
        max_new_tokens=settings.max_new_tokens,
        temperature=settings.temperature,
    )
    return text, passages


def _print_result(answer: str, passages: list[Passage]) -> None:
    print("\n--- answer ---")
    print(answer)
    print("\n--- sources ---")
    if not passages:
        print("(none)")
        return
    for i, passage in enumerate(passages, start=1):  # 1-based labels for display
        src = passage.source or "?"
        score = f"{passage.score:.4f}" if passage.score is not None else "n/a"
        first_line = (passage.text.splitlines() or [""])[0]  # one-line preview
        print(f"[{i}] {src} score={score}")
        print(f"    {first_line}")


def _run_once(settings: Settings, question: str) -> int:
    try:
        answer, passages = answer_question(settings, question)
    except Exception as exc:
        logger.exception("RAG failed")
        print(f"error: {exc}", file=sys.stderr)
        return 1
    _print_result(answer, passages)
    return 0


def _run_loop(settings: Settings) -> int:
    print("watsonx RAG chat (empty line or Ctrl-D to exit)")
    while True:
        try:
            question = input("\n> ").strip()
        except EOFError, KeyboardInterrupt:
            print()
            return 0
        if not question:
            return 0
        code = _run_once(settings, question)
        if code != 0:
            return code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="watsonx RAG CLI")
    parser.add_argument(
        "question",
        nargs="?",
        help="one-shot question; omit for a thin interactive loop",
    )
    args = parser.parse_args(argv)

    try:
        settings = load_settings()
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1

    if args.question:
        return _run_once(settings, args.question)
    return _run_loop(settings)


if __name__ == "__main__":
    raise SystemExit(main())
