"""MasonRAG: retrieval-augmented question answering over the George Mason University
catalog. This file is the command line; each stage lives in its own module.

AIT 626-001 Natural Language Processing: Theory and Practice, Fall 2026,
Dr. Duoduo (Lindi) Liao. Team 1: Joy Donald Singavarapu and Qusai Jouda.

    config.py      paths, constants, shared text helpers
    crawl.py       catalog crawl and HTML cleaning
    chunking.py    master page table and 300-token chunks
    indexes.py     TF-IDF, BM25, dense embeddings
    facts.py       course credits, prerequisites, programs
    retrieval.py   four retrievers, rank fusion, answer()
    generation.py  grounded prompt, cached Ollama, citations
    gold.py        the 100-question gold set
    evaluation.py  retrieval metrics, abstention threshold
    scoring.py     token F1, exact match, citations, refusals
    masonrag.py    status, validation, packaging, commands

One subcommand per pipeline stage (setup and expected output in README.md):

    # catalog.gmu.edu course, program and AP.1-AP.7 policy pages
    python masonrag.py crawl
    # master page table and 300-token chunks, 50-token overlap
    python masonrag.py prepare
    # TF-IDF, BM25 and BGE-small dense embeddings
    python masonrag.py build-indexes
    # 100-question draft for the team to verify by hand
    python masonrag.py make-gold
    # Recall@3/5/10 and MRR of four retrievers on the test split
    python masonrag.py evaluate
    # abstention threshold tuned on the 20 development questions
    python masonrag.py calibrate
    # grounded answers for the 80 test questions, scored
    python masonrag.py generate-eval
    python masonrag.py ask "How many credits is AIT 626?"
    # every artifact and gold-set review field present
    python masonrag.py validate
    python masonrag.py package         # the validated folder as AIT626_Team1_sys.zip

References:
- George Mason University Catalog, https://catalog.gmu.edu/
- Robertson and Zaragoza, The Probabilistic Relevance Framework: BM25 and Beyond, 2009
  (Okapi BM25, implemented in indexes.py)
- Xiao et al., C-Pack: Packaged Resources To Advance General Chinese Embedding, 2023
  (BAAI/bge-small-en-v1.5)
- Reimers and Gurevych, Sentence-BERT, 2019, https://www.sbert.net/
- Cormack, Clarke and Buettcher, Reciprocal Rank Fusion, SIGIR 2009
- Rajpurkar et al., SQuAD, 2016 (token F1 and exact match)
- Ollama, https://ollama.com/ ; Llama 3.2 1B Instruct GGUF by bartowski on Hugging Face
"""

from __future__ import annotations

import argparse
import functools
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from chunking import build_chunks, build_master_pages
from config import DEFAULT_DENSE_MODEL, DEFAULT_LLM_MODEL, PATHS, is_true
from crawl import crawl_catalog
from evaluation import evaluate_retrievers, tune_abstention_threshold
from gold import load_gold, make_gold_dataset
from indexes import build_indexes
from retrieval import MasonRAG
from scoring import evaluate_generation

CODE_FILES = (
    "masonrag.py",
    "config.py",
    "crawl.py",
    "chunking.py",
    "indexes.py",
    "facts.py",
    "retrieval.py",
    "generation.py",
    "gold.py",
    "evaluation.py",
    "scoring.py",
)


def artifact_files() -> dict[str, Path]:
    return {
        "Course pages": PATHS.raw / "gmu_course_pages.jsonl",
        "Program pages": PATHS.raw / "gmu_program_pages.jsonl",
        "Policy pages": PATHS.raw / "gmu_policy_pages.jsonl",
        "Master pages": PATHS.master_pages,
        "300-token chunks": PATHS.chunks,
        "TF-IDF index": PATHS.models / "tfidf_index.joblib",
        "TF-IDF matrix": PATHS.models / "tfidf_matrix.npz",
        "BM25 index": PATHS.models / "bm25_index.joblib",
        "Dense embeddings": PATHS.models / "bge_dense_embeddings.npy",
        "Gold questions": PATHS.gold,
        "Retrieval summary": PATHS.outputs / "retrieval_summary.csv",
        "Abstention threshold": PATHS.outputs / "abstention_threshold.json",
        "RAG evaluation": PATHS.outputs / "rag_answer_evaluation.csv",
    }


def show_status() -> None:
    print(f"Project root: {PATHS.root}")
    for label, path in artifact_files().items():
        print(f"{'READY' if path.exists() else 'MISSING':7} {label:22} {path}")


def gold_checks(gold: pd.DataFrame) -> list[tuple[str, bool, str]]:
    answerable = gold["answerable"].map(is_true)
    splits = gold["split"].value_counts().to_dict()
    split_is_20_80 = splits.get("development") == 20 and splits.get("test") == 80
    return [
        ("Gold set has 100 rows", len(gold) == 100, str(len(gold))),
        ("Development/test split is 20/80", split_is_20_80, str(splits)),
        (
            "Every answerable row has a source URL",
            bool(gold.loc[answerable, "source_url"].str.startswith("https://").all()),
            "official URL required",
        ),
        (
            "Draft author markers have been replaced",
            not gold["created_by"].str.contains("AUTO-DRAFT", case=False).any(),
            "manual team work required",
        ),
        (
            "Every row has an independent verifier",
            not gold["verified_by"].str.contains("REVIEW REQUIRED", case=False).any()
            and gold["verified_by"].str.strip().ne("").all(),
            "manual cross-check required",
        ),
    ]


def validate_final_project() -> bool:
    """Every artifact, code file and manual review field the submission needs."""
    code_files = {
        "README": PATHS.root / "README.md",
        "Streamlit app": PATHS.root / "app.py",
        **{f"Code {name}": PATHS.root / name for name in CODE_FILES},
    }
    required = {**code_files, **artifact_files()}
    file_checks = [
        (label, path.exists(), str(path)) for label, path in required.items()
    ]
    review_checks = gold_checks(load_gold()) if PATHS.gold.exists() else []
    checks = file_checks + review_checks

    width = max(len(label) for label, _, _ in checks)
    for label, passed, detail in checks:
        print(f"{'PASS' if passed else 'FAIL':4}  {label:<{width}}  {detail}")
    passed = all(result for _, result, _ in checks)
    print("\nFinal validation:", "PASSED" if passed else "NOT READY")
    return passed


def package_submission() -> Path:
    """Validate, then zip the project folder as MasonRAG_Team1/ into
    AIT626_Team1_sys.zip.
    """
    if not validate_final_project():
        raise RuntimeError(
            "The project is not ready to package. Complete every failed check first."
        )

    output_zip = PATHS.root.parent / "AIT626_Team1_sys.zip"
    excluded_parts = {
        "__pycache__",
        ".git",
        ".ipynb_checkpoints",
        ".venv",
        ".pytest_cache",
        ".DS_Store",
    }
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file_path in sorted(PATHS.root.rglob("*")):
            if file_path.is_file() and not excluded_parts.intersection(file_path.parts):
                archive_name = Path("MasonRAG_Team1") / file_path.relative_to(
                    PATHS.root
                )
                archive.write(file_path, arcname=archive_name)
    print(f"Created final submission archive: {output_zip}")
    return output_zip


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MasonRAG complete project pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("status", help="Show completed and missing project artifacts")
    subparsers.add_parser("crawl", help="Crawl courses, programs, and AP.1-AP.7")
    subparsers.add_parser("prepare", help="Build master pages and 300-token chunks")

    build = subparsers.add_parser(
        "build-indexes", help="Build TF-IDF, BM25, and dense indexes"
    )
    build.add_argument("--dense-model", default=DEFAULT_DENSE_MODEL)

    subparsers.add_parser("make-gold", help="Create a 100-question review-ready draft")
    subparsers.add_parser("evaluate", help="Calculate Recall@3/5/10 and MRR")
    subparsers.add_parser(
        "calibrate", help="Tune abstention on 20 development questions"
    )
    subparsers.add_parser(
        "validate", help="Check all final artifacts and manual review fields"
    )
    subparsers.add_parser("package", help="Validate and create AIT626_Team1_sys.zip")

    ask = subparsers.add_parser("ask", help="Ask MasonRAG one question")
    ask.add_argument("question")
    ask.add_argument("--top-k", type=int, default=5)
    ask.add_argument("--threshold", type=float, default=None)
    ask.add_argument("--llm-model", default=DEFAULT_LLM_MODEL)

    generation = subparsers.add_parser(
        "generate-eval", help="Generate and score test answers"
    )
    generation.add_argument("--limit", type=int, default=None)
    generation.add_argument("--llm-model", default=DEFAULT_LLM_MODEL)
    return parser


def print_answer(result: dict[str, Any]) -> None:
    print(f"Answer: {result['answer']}")
    print(
        f"Dense confidence: {result['confidence']:.4f} "
        f"(threshold {result['threshold']:.4f})"
    )
    print(f"Route: {result['reason']}")
    for number, source in enumerate(result["sources"], start=1):
        print(f"Source {number}: {source['title']} — {source['url']}")


def prepare() -> None:
    build_chunks(build_master_pages())


def main() -> None:
    args = build_parser().parse_args()
    offline = {
        "status": show_status,
        "package": package_submission,
        "crawl": crawl_catalog,
        "prepare": prepare,
        "build-indexes": functools.partial(
            build_indexes, getattr(args, "dense_model", DEFAULT_DENSE_MODEL)
        ),
        "make-gold": make_gold_dataset,
    }
    if args.command == "validate":
        raise SystemExit(0 if validate_final_project() else 1)
    if args.command in offline:
        offline[args.command]()
        return

    engine = MasonRAG()
    if args.command == "evaluate":
        evaluate_retrievers(engine)
    elif args.command == "calibrate":
        tune_abstention_threshold(engine)
    elif args.command == "ask":
        result = engine.answer(
            args.question,
            top_k=args.top_k,
            threshold=args.threshold,
            llm_model=args.llm_model,
        )
        print_answer(result)
    elif args.command == "generate-eval":
        evaluate_generation(engine, limit=args.limit, llm_model=args.llm_model)


if __name__ == "__main__":
    main()
