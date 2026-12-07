"""The retrieval engine: four retrievers over the same chunks (TF-IDF cosine, BM25,
dense BGE cosine, and a hybrid that fuses the BM25 and dense rankings with reciprocal
rank fusion), and MasonRAG.answer(), which routes each question.

MasonRAG, AIT 626 Team 1.
"""

from __future__ import annotations

import functools
import operator
from typing import Any, Optional

import numpy as np
import pandas as pd

from chunking import load_chunks
from config import (
    DEFAULT_DENSE_MODEL,
    DEFAULT_LLM_MODEL,
    PATHS,
    QUERY_INSTRUCTION,
    REFUSAL_TEXT,
)
from evaluation import load_threshold
from facts import catalog_fact, unknown_course_codes
from generation import (
    _response,
    answer_text_only,
    cached_ollama_chat,
    citation_sources,
    cite_first,
    grounded_prompt,
    refuses,
    with_citations,
)
from indexes import (
    bm25_scores,
    dense_scores,
    load_bm25,
    load_tfidf,
    tfidf_scores,
    tokenize_for_bm25,
)

RESULT_COLUMNS = ["chunk_id", "page_id", "title", "url", "page_type", "chunk_text"]


def _validate_query(query: str, top_k: int) -> None:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a nonempty string")
    if top_k <= 0:
        raise ValueError("top_k must be positive")


def reciprocal_rank_fusion(
    ranked: dict[str, pd.DataFrame], constant: int = 60
) -> pd.DataFrame:
    """RRF(d) = sum over retrievers r of 1 / (constant + rank_r(d)), over the lists
    that contain d.

    Each table is a search_* result with columns chunk_id, rank and <name>_score.
    Ranks are fused instead of raw scores because BM25 and cosine scores live on
    different scales. The result keeps one row per candidate with both ranks and
    scores, ordered by rrf_score descending.
    """
    candidates = pd.concat(
        [table["chunk_id"] for table in ranked.values()]
    ).drop_duplicates()

    def ranks_of(name: str) -> pd.DataFrame:
        columns = ["chunk_id", "rank", f"{name}_score"]
        return ranked[name][columns].rename(columns={"rank": f"{name}_rank"})

    def join(left: pd.DataFrame, name: str) -> pd.DataFrame:
        return left.merge(ranks_of(name), on="chunk_id", how="left")

    fused = functools.reduce(
        join, ranked, pd.DataFrame({"chunk_id": candidates.to_numpy()})
    )
    rank_columns = [f"{name}_rank" for name in ranked]
    reciprocal_ranks = (1.0 / (constant + fused[rank_columns])).fillna(0.0)
    per_retriever = (reciprocal_ranks[column] for column in rank_columns)
    rrf_score = functools.reduce(operator.add, per_retriever)
    fused.insert(1, "rrf_score", rrf_score)
    return fused.sort_values("rrf_score", ascending=False)


class MasonRAG:
    """The saved indexes with the four retrievers; answer() composes facts.py and
    generation.py on them.
    """

    def __init__(self, dense_model_name: Optional[str] = None) -> None:
        self.chunks = load_chunks()
        self.tfidf = load_tfidf(PATHS.models)
        self.bm25 = load_bm25(PATHS.models / "bm25_index.joblib")
        self.embeddings = np.load(PATHS.models / "bge_dense_embeddings.npy")

        import torch
        from sentence_transformers import SentenceTransformer

        saved_name = PATHS.models / "dense_model_name.txt"
        if dense_model_name:
            self.dense_model_name = dense_model_name
        elif saved_name.exists():
            self.dense_model_name = saved_name.read_text(encoding="utf-8").strip()
        else:
            self.dense_model_name = DEFAULT_DENSE_MODEL
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dense_model = SentenceTransformer(self.dense_model_name, device=device)

    def _results(
        self, indices: np.ndarray, scores: np.ndarray, score_name: str
    ) -> pd.DataFrame:
        results = self.chunks.iloc[indices][RESULT_COLUMNS].copy()
        results.insert(0, "rank", range(1, len(results) + 1))
        results.insert(1, score_name, scores)
        return results.reset_index(drop=True)

    def search_tfidf(self, query: str, top_k: int = 5) -> pd.DataFrame:
        """Cosine between the unit TF-IDF vectors of the query and of every chunk."""
        _validate_query(query, top_k)
        scores = tfidf_scores(self.tfidf, query)
        indices = np.argsort(scores)[::-1][:top_k]
        return self._results(indices, scores[indices], "tfidf_score")

    def search_bm25(self, query: str, top_k: int = 5) -> pd.DataFrame:
        """Okapi BM25 (k1 = 1.5, b = 0.75) over the tokens of tokenize_for_bm25."""
        _validate_query(query, top_k)
        scores = bm25_scores(self.bm25, tokenize_for_bm25(query))
        indices = np.argsort(scores)[::-1][:top_k]
        return self._results(indices, scores[indices], "bm25_score")

    def search_dense(self, query: str, top_k: int = 5) -> pd.DataFrame:
        """Cosine of unit BGE embeddings; the query carries the model's retrieval
        instruction.
        """
        _validate_query(query, top_k)
        query_embedding = self.dense_model.encode(
            [QUERY_INSTRUCTION + query.strip()],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")[0]
        scores = dense_scores(self.embeddings, query_embedding)
        indices = np.argsort(scores)[::-1][:top_k]
        return self._results(indices, scores[indices], "dense_score")

    def dense_confidence(self, query: str) -> float:
        """The top-1 dense cosine: the quantity the abstention threshold is compared
        against.
        """
        return float(self.search_dense(query, top_k=1).iloc[0]["dense_score"])

    def search_hybrid(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 50,
        rrf_constant: int = 60,
    ) -> pd.DataFrame:
        """Reciprocal rank fusion of the top candidate_k BM25 and dense results."""
        _validate_query(query, top_k)
        candidates = {
            "bm25": self.search_bm25(query, candidate_k),
            "dense": self.search_dense(query, candidate_k),
        }
        fused = (
            reciprocal_rank_fusion(candidates, rrf_constant)
            .head(top_k)
            .reset_index(drop=True)
        )
        fused.insert(0, "rank", range(1, len(fused) + 1))
        return fused.merge(self.chunks[RESULT_COLUMNS], on="chunk_id", how="left")

    def answer(
        self,
        query: str,
        top_k: int = 5,
        threshold: Optional[float] = None,
        llm_model: str = DEFAULT_LLM_MODEL,
    ) -> dict[str, Any]:
        """Unknown course -> refuse; catalog fact -> exact answer; low confidence ->
        refuse; otherwise the grounded model. Facts come before the gate so that a
        listed course is answered even when its dense score falls below the threshold.
        """
        retrieved = self.search_hybrid(query, top_k=top_k)
        confidence = self.dense_confidence(query)
        threshold = load_threshold(default=0.0) if threshold is None else threshold
        sources = citation_sources(query, retrieved)
        respond = functools.partial(
            _response,
            query,
            confidence=confidence,
            threshold=threshold,
            retrieved=retrieved,
        )
        refuse = functools.partial(respond, REFUSAL_TEXT, refused=True, sources=sources)
        answer = functools.partial(respond, refused=False)

        unknown = unknown_course_codes(query)
        if unknown:
            return refuse(
                sources=[], reason=f"course code not in catalog: {', '.join(unknown)}"
            )
        fact = catalog_fact(query)
        if fact is not None:
            cited = cite_first(fact, sources)
            return answer(
                with_citations(fact.answer, cited), sources=cited, reason="catalog fact"
            )
        if confidence < threshold:
            return refuse(reason="confidence below threshold")
        raw = cached_ollama_chat(grounded_prompt(query, retrieved), llm_model)
        if refuses(raw):
            return refuse(reason="model found no answer in the passages")
        text = with_citations(answer_text_only(raw), sources)
        return answer(text, sources=sources, reason="grounded generation")
