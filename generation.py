"""Grounded answering with a local LLM: the model sees only the retrieved passages, and
the program attaches the citations.

MasonRAG, AIT 626 Team 1.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from config import (
    DEFAULT_LLM_MODEL,
    PATHS,
    REFUSAL_TEXT,
    normalize_answer,
    normalize_url,
)
from facts import Fact, first_occurrences


def _response(
    query: str,
    answer: str,
    *,
    refused: bool,
    confidence: float,
    threshold: float,
    sources: list[dict[str, str]],
    retrieved: pd.DataFrame,
    reason: str = "",
) -> dict[str, Any]:
    return {
        "query": query,
        "answer": answer,
        "refused": refused,
        "confidence": confidence,
        "threshold": threshold,
        "sources": sources,
        "retrieved": retrieved,
        "reason": reason,
    }


def distinct_sources(results: pd.DataFrame) -> list[dict[str, str]]:
    """One (title, url) per page in retrieval order."""
    pages = (
        (row.url, {"title": row.title, "url": row.url})
        for row in results.itertuples(index=False)
    )
    return list(first_occurrences(pages).values())


def citation_sources(
    query: str, results: pd.DataFrame, limit: int = 3
) -> list[dict[str, str]]:
    """Distinct retrieved pages; the subject's course page first for a course-code
    question.
    """
    sources = [
        source
        for source in distinct_sources(results)
        if "/wiztest/" not in source["url"].lower()
    ]
    course_match = re.search(r"\b([A-Za-z]{2,6})\s*[- ]?\s*\d{3}\b", query)
    if not course_match:
        return sources[:limit]
    subject = course_match.group(1).lower()
    subject_page = normalize_url(f"https://catalog.gmu.edu/courses/{subject}/")

    def is_not_subject_page(source: dict[str, str]) -> bool:
        return normalize_url(source["url"]) != subject_page

    return sorted(sources, key=is_not_subject_page)[:limit]


def cite_first(
    fact: Fact, sources: list[dict[str, str]], limit: int = 3
) -> list[dict[str, str]]:
    """The fact's own catalog page leads the citations; the other retrieved pages
    follow.
    """

    def same_page(source: dict[str, str]) -> bool:
        return normalize_url(source["url"]) == normalize_url(fact.url)

    fact_page = {"title": fact.title, "url": fact.url}
    lead = next((source for source in sources if same_page(source)), fact_page)
    others = [source for source in sources if not same_page(source)]
    return [lead, *others][:limit]


def with_citations(text: str, sources: list[dict[str, str]]) -> str:
    citation_lines = [
        f"SOURCE {number}: {source['url']}"
        for number, source in enumerate(sources, start=1)
    ]
    return "\n".join([text, *citation_lines])


def grounded_prompt(query: str, retrieved: pd.DataFrame) -> str:
    """The numbered passages and the one-sentence answer format the model is held to."""
    context = "\n\n".join(
        f"SOURCE {number}\nTitle: {row.title}\nURL: {row.url}\n"
        f"Passage: {row.chunk_text}"
        for number, row in enumerate(retrieved.itertuples(index=False), start=1)
    )
    return f"""
You are MasonRAG, a question-answering system for the GMU catalog.

Use only the supplied catalog passages. Return exactly one line containing one
direct sentence of no more than 25 words. Do not include URLs, citations,
bullets, numbering, introductions, markdown, or additional facts. Do not state
a course level unless the question asks for it. Do not confuse course credits
with program or concentration totals. The program will attach source URLs.

If the passages do not contain the answer, respond exactly:
{REFUSAL_TEXT}

QUESTION:
{query}

CATALOG PASSAGES:
{context}
""".strip()


def refuses(raw_answer: str) -> bool:
    return normalize_answer(REFUSAL_TEXT) in normalize_answer(raw_answer)


def _cache_records(cache_file: Path) -> list[dict[str, Any]]:
    if not cache_file.exists():
        return []
    lines = cache_file.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def generate_with_ollama(prompt: str, model: str) -> str:
    """One deterministic completion: temperature 0, seed 42, at most 96 new tokens."""
    try:
        import ollama
    except ImportError as exc:
        raise RuntimeError(
            "Install the `ollama` Python package before generation"
        ) from exc
    try:
        response = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0, "num_predict": 96, "num_ctx": 4096, "seed": 42},
        )
    except Exception as exc:
        raise RuntimeError(
            "Ollama generation failed. "
            "Start `ollama serve` and pull the configured model."
        ) from exc
    return response["message"]["content"].strip()


def remember_response(cache_file: Path, cache_key: str, model: str, text: str) -> None:
    record = {"key": cache_key, "model": model, "response": text}
    with cache_file.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")


def cached_ollama_chat(prompt: str, model: str = DEFAULT_LLM_MODEL) -> str:
    """One generation per (model, prompt): the response is saved and replayed."""
    cache_file = PATHS.outputs / "llm_cache.jsonl"
    cache_key = hashlib.sha256(f"{model}\n{prompt}".encode("utf-8")).hexdigest()
    replayed = next(
        (
            record["response"]
            for record in _cache_records(cache_file)
            if record.get("key") == cache_key
        ),
        None,
    )
    if replayed is not None:
        return str(replayed)
    text = generate_with_ollama(prompt, model)
    remember_response(cache_file, cache_key, model, text)
    return text


def answer_line(line: str) -> str:
    return re.sub(r"(?i)^\s*ANSWER\s*:\s*", "", line).strip()


def is_answer_text(line: str) -> bool:
    return (
        bool(line)
        and not re.match(r"(?i)^\s*SOURCE", line)
        and not re.search(r"https?://", line)
    )


def answer_text_only(text: str) -> str:
    """The answer sentence without model labels, URLs and SOURCE lines."""
    lines = [answer_line(line) for line in str(text).strip().splitlines()]
    kept = [line for line in lines if is_answer_text(line)]
    return re.sub(r"https?://\S+", "", " ".join(kept)).strip(" []()")
