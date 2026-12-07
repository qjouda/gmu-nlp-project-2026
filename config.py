"""Configuration, paths and the small text helpers every module shares.

MasonRAG, AIT 626 Team 1.
The project root is the directory of this file; MASONRAG_HOME overrides it.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BASE_URL = "https://catalog.gmu.edu"
COURSES_INDEX_URL = f"{BASE_URL}/courses/"
PROGRAMS_INDEX_URL = f"{BASE_URL}/programs/"
POLICIES_INDEX_URL = f"{BASE_URL}/policies/academic/"

CATALOG_YEAR = "2026-2027"
DEFAULT_CHUNK_SIZE = 300
DEFAULT_CHUNK_OVERLAP = 50
DEFAULT_DENSE_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_LLM_MODEL = "hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF:latest"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
REFUSAL_TEXT = "This information is not covered in the available GMU catalog."


def project_root() -> Path:
    configured = os.environ.get("MASONRAG_HOME")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parent


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def outputs(self) -> Path:
        return self.root / "outputs"

    @property
    def gold(self) -> Path:
        return self.root / "data" / "gold_questions.csv"

    @property
    def master_pages(self) -> Path:
        return self.processed / "gmu_catalog_master_pages.jsonl"

    @property
    def chunks(self) -> Path:
        return self.processed / f"gmu_catalog_chunks_{DEFAULT_CHUNK_SIZE}.jsonl"

    def ensure(self) -> None:
        for directory in (self.raw, self.processed, self.models, self.outputs):
            directory.mkdir(parents=True, exist_ok=True)


PATHS = Paths(project_root())
PATHS.ensure()


def normalize_url(url: str) -> str:
    return str(url).strip().rstrip("/").lower()


def is_true(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1"}


def normalize_answer(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(text).lower()))
