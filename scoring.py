"""Answer scoring: SQuAD-style token F1 and exact match against the reference answer,
citation accuracy, refusal recall on unanswerable questions and false refusals on
answerable ones.

MasonRAG, AIT 626 Team 1.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any, Optional

import pandas as pd
from tqdm.auto import tqdm

from config import DEFAULT_LLM_MODEL, PATHS, is_true, normalize_answer, normalize_url
from evaluation import load_threshold
from generation import answer_text_only
from gold import load_gold

if TYPE_CHECKING:
    from retrieval import MasonRAG


def token_f1(prediction: str, reference: str) -> float:
    """F1 = 2PR / (P + R); P and R from the multiset overlap of normalized tokens."""
    predicted, gold = (
        normalize_answer(prediction).split(),
        normalize_answer(reference).split(),
    )
    if not predicted or not gold:
        return float(predicted == gold)
    overlap = sum((Counter(predicted) & Counter(gold)).values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(predicted), overlap / len(gold)
    return 2 * precision * recall / (precision + recall)


def score_answer(row: Any, result: dict[str, Any], threshold: float) -> dict[str, Any]:
    """One gold row and the system's answer -> the metrics row of
    rag_answer_evaluation.csv.
    """
    answerable = is_true(row.answerable)
    gold_url = normalize_url(row.source_url)
    cited_urls = {normalize_url(source["url"]) for source in result["sources"]}
    answer_only = answer_text_only(result["answer"])
    # A refused answerable question scores 0, not the overlap of the refusal sentence.
    false_refusal = answerable and result["refused"]
    return {
        "question_id": row.question_id,
        "question": row.question,
        "question_type": row.question_type,
        "reference_answer": row.reference_answer,
        "generated_answer": result["answer"],
        "answerable": answerable,
        "refused": result["refused"],
        "dense_confidence": result["confidence"],
        "threshold": threshold,
        "exact_match": int(
            normalize_answer(answer_only) == normalize_answer(row.reference_answer)
        ),
        "token_f1": (
            0.0 if false_refusal else token_f1(answer_only, row.reference_answer)
        ),
        "retrieval_source_correct": int(answerable and gold_url in cited_urls),
        "citation_correct": int(
            answerable and gold_url in normalize_url(result["answer"])
        ),
        "source_urls": " | ".join(source["url"] for source in result["sources"]),
        "reason": result["reason"],
    }


def generation_summary(results: pd.DataFrame) -> pd.DataFrame:
    """Per question type and overall: token F1, exact match, citation accuracy and
    refusal rates.
    """
    answerable = results[results["answerable"]]
    by_type = answerable.assign(group=answerable["question_type"])
    overall = answerable.assign(group="all answerable")
    groups = pd.concat([by_type, overall])
    summary = groups.groupby("group", sort=False).agg(
        questions=("question_id", "count"),
        token_f1=("token_f1", "mean"),
        exact_match=("exact_match", "mean"),
        citation_accuracy=("citation_correct", "mean"),
        retrieval_source_accuracy=("retrieval_source_correct", "mean"),
        false_refusal_rate=("refused", "mean"),
    )
    unanswerable = results[~results["answerable"]]
    if len(unanswerable):
        summary.loc["unanswerable", "questions"] = len(unanswerable)
        summary.loc["unanswerable", "refusal_recall"] = unanswerable["refused"].mean()
    return summary


def evaluate_generation(
    engine: MasonRAG,
    limit: Optional[int] = None,
    llm_model: str = DEFAULT_LLM_MODEL,
) -> pd.DataFrame:
    test = load_gold().query("split == 'test'")
    test = test.head(limit) if limit else test
    threshold = load_threshold(default=0.0)

    def scored_row(row: Any) -> dict[str, Any]:
        result = engine.answer(row.question, threshold=threshold, llm_model=llm_model)
        return score_answer(row, result, threshold)

    progress = tqdm(test.itertuples(index=False), total=len(test), desc="RAG answers")
    results = pd.DataFrame(scored_row(row) for row in progress)
    results.to_csv(PATHS.outputs / "rag_answer_evaluation.csv", index=False)
    if not results.empty:
        summary = generation_summary(results)
        summary.to_csv(PATHS.outputs / "generation_summary.csv")
        print(summary.round(3).to_string())
    return results
