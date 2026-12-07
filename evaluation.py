"""Retrieval evaluation and abstention calibration. Metrics use the 80-question test
split only; the 20 development questions set the threshold.

MasonRAG, AIT 626 Team 1.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Callable, Optional

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from config import PATHS, is_true, normalize_url
from gold import load_gold

if TYPE_CHECKING:
    from retrieval import MasonRAG


def gold_rank(results: pd.DataFrame, gold_url: str) -> int:
    """1-based rank of the gold page among the results, 0 when it is absent."""
    hits = results.index[results["url"].map(normalize_url) == normalize_url(gold_url)]
    return int(results.loc[hits[0], "rank"]) if len(hits) else 0


def rank_metrics(rank: int) -> dict[str, float]:
    """Recall@K is 1 when the gold page ranks within K; reciprocal rank is 1/rank, 0
    when absent.
    """
    return {
        "gold_rank": rank,
        "recall_at_3": int(1 <= rank <= 3),
        "recall_at_5": int(1 <= rank <= 5),
        "recall_at_10": int(1 <= rank <= 10),
        "reciprocal_rank": 1.0 / rank if rank else 0.0,
    }


def retrieval_record(
    row: Any, method: str, search: Callable[..., pd.DataFrame]
) -> dict[str, Any]:
    """One gold question under one retriever: where its gold page ranked, top 10."""
    rank = gold_rank(search(row.question, top_k=10), row.source_url)
    return {
        "question_id": row.question_id,
        "question": row.question,
        "method": method,
        "gold_url": row.source_url,
        **rank_metrics(rank),
    }


def evaluate_retrievers(
    engine: MasonRAG, gold: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    gold = load_gold() if gold is None else gold
    answerable = gold[(gold["split"] == "test") & gold["answerable"].map(is_true)]
    methods = {
        "tfidf": engine.search_tfidf,
        "bm25": engine.search_bm25,
        "dense": engine.search_dense,
        "hybrid": engine.search_hybrid,
    }
    progress = tqdm(
        answerable.itertuples(index=False), total=len(answerable), desc="Evaluation"
    )
    details = pd.DataFrame(
        retrieval_record(row, method, search)
        for row in progress
        for method, search in methods.items()
    )
    summary = (
        details.groupby("method", as_index=False)
        .agg(
            questions=("question_id", "count"),
            recall_at_3=("recall_at_3", "mean"),
            recall_at_5=("recall_at_5", "mean"),
            recall_at_10=("recall_at_10", "mean"),
            mrr=("reciprocal_rank", "mean"),
        )
        .sort_values("recall_at_5", ascending=False)
    )
    details.to_csv(PATHS.outputs / "retrieval_evaluation.csv", index=False)
    summary.to_csv(PATHS.outputs / "retrieval_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))
    return summary


def gate_quality(
    scored: pd.DataFrame, threshold: float
) -> tuple[float, float, float, float]:
    """(balanced accuracy, refusal recall, acceptance recall, threshold) at one
    threshold.
    """
    accepted = scored["score"] >= threshold
    answerable = scored["answerable"]
    acceptance_recall = float(accepted[answerable].mean()) if answerable.any() else 0.0
    refusal_recall = (
        float((~accepted[~answerable]).mean()) if (~answerable).any() else 0.0
    )
    balanced_accuracy = (acceptance_recall + refusal_recall) / 2.0
    return (balanced_accuracy, refusal_recall, acceptance_recall, float(threshold))


def tune_abstention_threshold(engine: MasonRAG) -> float:
    """The top-1 dense score threshold with the best balanced accuracy on the
    development split.
    """
    development = load_gold().query("split == 'development'")
    rows = development.itertuples(index=False)
    progress = tqdm(rows, total=len(development), desc="Threshold data")
    scored = pd.DataFrame(
        {
            "question_id": row.question_id,
            "score": engine.dense_confidence(row.question),
            "answerable": is_true(row.answerable),
        }
        for row in progress
    )
    grid = np.linspace(0.2, 0.9, 141)
    observed = scored["score"].to_numpy(dtype=float)
    candidates = np.unique(np.concatenate([grid, observed]))
    balanced_accuracy, refusal_recall, acceptance_recall, threshold = max(
        gate_quality(scored, candidate) for candidate in candidates
    )
    result = {
        "threshold": threshold,
        "balanced_accuracy": balanced_accuracy,
        "unanswerable_refusal_recall": refusal_recall,
        "answerable_acceptance_recall": acceptance_recall,
        "development_questions": len(scored),
    }
    threshold_file = PATHS.outputs / "abstention_threshold.json"
    threshold_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    scored.to_csv(PATHS.outputs / "abstention_development_scores.csv", index=False)
    print(json.dumps(result, indent=2))
    return threshold


def load_threshold(default: float = 0.0) -> float:
    path = PATHS.outputs / "abstention_threshold.json"
    if not path.exists():
        return default
    return float(json.loads(path.read_text(encoding="utf-8"))["threshold"])
