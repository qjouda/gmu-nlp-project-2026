"""The master page table and its 300-token chunks.

MasonRAG, AIT 626 Team 1.
"""

from __future__ import annotations

import hashlib
from typing import Any, Optional

import pandas as pd
from tqdm.auto import tqdm

from config import CATALOG_YEAR, DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, PATHS


def page_id(url: str) -> str:
    """A stable short id per page: the first 12 hex digits of the SHA-1 of its URL."""
    return "GMU-" + hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]


def build_master_pages() -> pd.DataFrame:
    """Concatenate the three page families, drop duplicate URLs, assign stable page
    ids.
    """
    files = [
        PATHS.raw / "gmu_course_pages.jsonl",
        PATHS.raw / "gmu_program_pages.jsonl",
        PATHS.raw / "gmu_policy_pages.jsonl",
    ]
    missing = [str(path) for path in files if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing raw page datasets: {missing}")

    master = (
        pd.concat(
            [pd.read_json(path, lines=True) for path in files],
            ignore_index=True,
            sort=False,
        )
        .drop_duplicates(subset=["url"], keep="first")
        .sort_values(["page_type", "url"])
        .reset_index(drop=True)
    )
    master["page_id"] = master["url"].map(page_id)
    master["catalog_year"] = CATALOG_YEAR
    master["source"] = "George Mason University Catalog"

    master.to_json(PATHS.master_pages, orient="records", lines=True, force_ascii=False)
    master.to_csv(PATHS.master_pages.with_suffix(".csv"), index=False)
    print(f"Saved {len(master)} unique catalog pages to {PATHS.master_pages}")
    return master


def load_master_pages() -> pd.DataFrame:
    if not PATHS.master_pages.exists():
        raise FileNotFoundError(
            f"Master page dataset not found at {PATHS.master_pages}; "
            "run `prepare` first"
        )
    return pd.read_json(PATHS.master_pages, lines=True)


def token_window(
    tokenizer: Any, token_ids: list[int], start: int, end: int
) -> dict[str, Any]:
    window = token_ids[start:end]
    return {
        "chunk_text": tokenizer.decode(window).strip(),
        "start_token": start,
        "end_token": end,
        "token_count": len(window),
    }


def token_chunker(
    text: str, chunk_size: int = 300, overlap: int = 50
) -> list[dict[str, Any]]:
    """Windows of chunk_size cl100k tokens, (chunk_size - overlap) tokens apart; the
    last window is the first one that reaches the end of the text."""
    import tiktoken

    if not isinstance(text, str):
        raise TypeError("Text must be a string")
    if not text.strip():
        return []
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0")

    tokenizer = tiktoken.get_encoding("cl100k_base")
    token_ids = tokenizer.encode(text)
    total = len(token_ids)
    step = chunk_size - overlap
    windows = [
        (start, min(start + chunk_size, total)) for start in range(0, total, step)
    ]
    last = next(index for index, (_, end) in enumerate(windows) if end >= total)
    chunks = [
        token_window(tokenizer, token_ids, start, end)
        for start, end in windows[: last + 1]
    ]
    return [chunk for chunk in chunks if chunk["chunk_text"]]


def chunk_records(
    page: pd.Series, chunk_size: int, overlap: int
) -> list[dict[str, Any]]:
    """One page -> its chunk rows; retrieval_text starts with the page title."""
    return [
        {
            "chunk_id": f"{page['page_id']}-C{index:04d}",
            "page_id": page["page_id"],
            "title": page["title"],
            "url": page["url"],
            "page_type": page["page_type"],
            "catalog_year": page.get("catalog_year", CATALOG_YEAR),
            "chunk_index": index,
            "chunk_size": chunk_size,
            "overlap": overlap,
            "start_token": chunk["start_token"],
            "end_token": chunk["end_token"],
            "token_count": chunk["token_count"],
            "chunk_text": chunk["chunk_text"],
            "retrieval_text": f"{page['title']}\n{chunk['chunk_text']}",
        }
        for index, chunk in enumerate(
            token_chunker(page["body_text"], chunk_size, overlap)
        )
    ]


def build_chunks(
    master: Optional[pd.DataFrame] = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> pd.DataFrame:
    if master is None:
        master = (
            load_master_pages() if PATHS.master_pages.exists() else build_master_pages()
        )

    pages = tqdm(master.iterrows(), total=len(master), desc="Chunking catalog pages")
    records = [
        record
        for _, page in pages
        for record in chunk_records(page, chunk_size, overlap)
    ]
    chunks = pd.DataFrame(records)
    if chunks["page_id"].nunique() != len(master):
        raise ValueError("Not every page is represented in the chunk dataset")
    if chunks["token_count"].max() > chunk_size or not chunks["chunk_id"].is_unique:
        raise ValueError("Chunk validation failed")

    output = PATHS.processed / f"gmu_catalog_chunks_{chunk_size}.jsonl"
    chunks.to_json(output, orient="records", lines=True, force_ascii=False)
    chunks.to_csv(output.with_suffix(".csv"), index=False)
    print(f"Saved {len(chunks)} chunks to {output}")
    return chunks


def load_chunks() -> pd.DataFrame:
    if not PATHS.chunks.exists():
        raise FileNotFoundError(
            f"Chunk dataset not found at {PATHS.chunks}. "
            "Run `python masonrag.py prepare` first."
        )
    return pd.read_json(PATHS.chunks, lines=True)
