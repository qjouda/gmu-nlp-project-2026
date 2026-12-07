"""Retrieval indexes: TF-IDF and Okapi BM25 implemented from their formulas, and the
dense BGE-small embeddings.

MasonRAG, AIT 626 Team 1.
"""

from __future__ import annotations

import functools
import math
import operator
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, NamedTuple

import joblib
import numpy as np
from scipy.sparse import csr_matrix, diags, load_npz, save_npz
from tqdm.auto import tqdm

from chunking import load_chunks
from config import DEFAULT_DENSE_MODEL, PATHS

# The English stop list distributed with scikit-learn, which traces back to the Glasgow
# Information Retrieval Group's list; kept here so no library is needed for it.
ENGLISH_STOP_WORDS = frozenset("""
    a about above across after afterwards again against all almost alone along
    already also although always am among amongst amoungst amount an and another any
    anyhow anyone anything anyway anywhere are around as at back be became because
    become becomes becoming been before beforehand behind being below beside besides
    between beyond bill both bottom but by call can cannot cant co con could couldnt
    cry de describe detail do done down due during each eg eight either eleven else
    elsewhere empty enough etc even ever every everyone everything everywhere except
    few fifteen fifty fill find fire first five for former formerly forty found four
    from front full further get give go had has hasnt have he hence her here
    hereafter hereby herein hereupon hers herself him himself his how however
    hundred i ie if in inc indeed interest into is it its itself keep last latter
    latterly least less ltd made many may me meanwhile might mill mine more moreover
    most mostly move much must my myself name namely neither never nevertheless next
    nine no nobody none noone nor not nothing now nowhere of off often on once one
    only onto or other others otherwise our ours ourselves out over own part per
    perhaps please put rather re same see seem seemed seeming seems serious several
    she should show side since sincere six sixty so some somehow someone something
    sometime sometimes somewhere still such system take ten than that the their them
    themselves then thence there thereafter thereby therefore therein thereupon
    these they thick thin third this those though three through throughout thru thus
    to together too top toward towards twelve twenty two un under until up upon us
    very via was we well were what whatever when whence whenever where whereafter
    whereas whereby wherein whereupon wherever whether which while whither who
    whoever whole whom whose why will with within without would yet you your yours
    yourself yourselves
    """.split())
TFIDF_TOKEN = re.compile(r"(?u)\b[A-Za-z0-9][A-Za-z0-9.\-]*\b")


class TfidfIndex(NamedTuple):
    """A fitted vocabulary with its idf weights and the L2-normalized chunk matrix."""

    vocabulary: dict[str, int]  # term -> column, terms in sorted order
    idf: np.ndarray  # float32, one weight per column
    matrix: Any  # scipy csr_matrix, one unit-length row per chunk


def tfidf_terms(text: str) -> list[str]:
    """Lowercase word tokens without stop words, followed by their adjacent bigrams."""
    words = [
        word
        for word in TFIDF_TOKEN.findall(text.lower())
        if word not in ENGLISH_STOP_WORDS
    ]
    bigrams = [f"{first} {second}" for first, second in zip(words, words[1:])]
    return words + bigrams


def tfidf_vocabulary(
    term_lists: list[list[str]],
    min_df: int = 2,
    max_df: float = 0.95,
    max_features: int = 120000,
) -> dict[str, int]:
    """Terms in at least min_df chunks and at most max_df of them; when more than
    max_features remain, the most frequent are kept. Columns follow sorted order.
    """
    n_docs = len(term_lists)
    document_frequency = Counter(term for terms in term_lists for term in set(terms))
    total_frequency = Counter(term for terms in term_lists for term in terms)
    kept = sorted(
        term
        for term, count in document_frequency.items()
        if min_df <= count <= max_df * n_docs
    )
    if len(kept) > max_features:
        # Ties at the cap are broken alphabetically (stable sort over the sorted terms),
        # so the vocabulary is the same on every machine.
        frequency = np.array([total_frequency[term] for term in kept], dtype=np.float32)
        most_frequent = np.argsort(-frequency, kind="stable")[:max_features]
        kept = [kept[position] for position in sorted(most_frequent)]
    return {term: column for column, term in enumerate(kept)}


# The TF-IDF weights are scikit-learn's smoothed variant of the class formula
# (AIT 626 M3.2, Vector Semantics, slide 17):
#   class:   tf = log10(count + 1)   idf = log(N / df), "often plus 1" on df
#   ours:    tf = 1 + ln(count)      idf = ln((1 + N) / (1 + df)) + 1
# Same idea: damped counts, rare terms weigh more, cosine to compare. The log base
# cancels under cosine. The variant matches TfidfVectorizer(sublinear_tf=True,
# smooth_idf=True), so this rewrite reproduced the first submission's TF-IDF results.


def smoothed_idf(term_lists: list[list[str]], vocabulary: dict[str, int]) -> np.ndarray:
    """idf(t) = log((1 + N) / (1 + df(t))) + 1, in float32."""
    document_frequency = Counter(term for terms in term_lists for term in set(terms))
    df = (
        np.array([document_frequency[term] for term in vocabulary], dtype=np.float32)
        + 1
    )
    return np.log((len(term_lists) + 1) / df) + 1.0


def tfidf_weights(
    counts: np.ndarray, columns: np.ndarray, idf: np.ndarray
) -> np.ndarray:
    """w = (1 + log f) * idf, the sublinear term frequency times the term's idf."""
    return (np.log(counts) + 1.0) * idf[columns]


def tfidf_vector(index: TfidfIndex, text: str) -> np.ndarray:
    """The unit-length TF-IDF vector of one text over the fitted vocabulary."""
    counts = Counter(
        index.vocabulary[term] for term in tfidf_terms(text) if term in index.vocabulary
    )
    if not counts:
        return np.zeros(len(index.vocabulary), dtype=np.float32)
    columns = np.fromiter(counts.keys(), dtype=np.int64)
    weights = tfidf_weights(
        np.fromiter(counts.values(), dtype=np.float32), columns, index.idf
    )
    unit = weights / np.sqrt(np.sum(weights * weights))
    return np.bincount(columns, weights=unit, minlength=len(index.vocabulary)).astype(
        np.float32
    )


def build_tfidf(texts: list[str]) -> TfidfIndex:
    """Fit the vocabulary and idf on the chunks and weight every chunk as a unit row."""
    term_lists = [tfidf_terms(text) for text in texts]
    vocabulary = tfidf_vocabulary(term_lists)
    idf = smoothed_idf(term_lists, vocabulary)
    per_chunk = [
        Counter(vocabulary[term] for term in terms if term in vocabulary)
        for terms in term_lists
    ]
    row_index = np.repeat(
        np.arange(len(per_chunk)), [len(counts) for counts in per_chunk]
    )
    columns = np.array(
        [column for counts in per_chunk for column in counts], dtype=np.int64
    )
    counts = np.array(
        [count for counts in per_chunk for count in counts.values()], dtype=np.float32
    )
    weighted = csr_matrix(
        (tfidf_weights(counts, columns, idf), (row_index, columns)),
        shape=(len(per_chunk), len(vocabulary)),
        dtype=np.float32,
    )
    norms = np.sqrt(np.asarray(weighted.multiply(weighted).sum(axis=1)).ravel())
    matrix = (diags((1.0 / norms).astype(np.float32)) @ weighted).tocsr()
    return TfidfIndex(vocabulary, idf, matrix)


def tfidf_scores(index: TfidfIndex, query: str) -> np.ndarray:
    """cos(w_q, w_d) for every chunk d; both sides are unit length, so a dot product."""
    return index.matrix @ tfidf_vector(index, query)


def save_tfidf(index: TfidfIndex, models: Path) -> None:
    joblib.dump(
        {"vocabulary": index.vocabulary, "idf": index.idf},
        models / "tfidf_index.joblib",
    )
    save_npz(models / "tfidf_matrix.npz", index.matrix)


def load_tfidf(models: Path) -> TfidfIndex:
    fitted = joblib.load(models / "tfidf_index.joblib")
    return TfidfIndex(
        fitted["vocabulary"], fitted["idf"], load_npz(models / "tfidf_matrix.npz")
    )


def dense_scores(embeddings: np.ndarray, query_embedding: np.ndarray) -> np.ndarray:
    """Cosine similarity of unit vectors: one inner product per chunk."""
    return embeddings @ query_embedding


def tokenize_for_bm25(text: str) -> list[str]:
    """Lowercase word tokens without stop words, plus one joined token per course code
    (ait_626).
    """
    text = str(text).lower()
    course_codes = re.findall(r"\b([a-z]{2,6})\s*[- ]?\s*(\d{3})\b", text)
    tokens = re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", text)
    tokens = [token for token in tokens if token not in ENGLISH_STOP_WORDS]
    tokens.extend(f"{subject}_{number}" for subject, number in course_codes)
    return tokens


class BM25Index(NamedTuple):
    """Everything BM25 needs, built once from the token lists of the chunks."""

    term_frequencies: tuple[dict[str, int], ...]  # per chunk: token -> count
    lengths: np.ndarray  # tokens per chunk
    average_length: float
    idf: dict[str, float]
    k1: float
    b: float


def document_frequencies(term_frequencies: Iterable[dict[str, int]]) -> dict[str, int]:
    """token -> number of chunks that contain it."""
    return Counter(token for frequencies in term_frequencies for token in frequencies)


def okapi_idf(
    df: dict[str, int], n_docs: int, epsilon: float = 0.25
) -> dict[str, float]:
    """idf(t) = log(N - df + 0.5) - log(df + 0.5); a negative value (a token in more
    than half the chunks) is replaced by epsilon times the mean idf (Okapi convention).
    """
    raw = {
        token: math.log(n_docs - count + 0.5) - math.log(count + 0.5)
        for token, count in df.items()
    }
    floor = epsilon * sum(raw.values()) / len(raw)
    return {token: value if value >= 0 else floor for token, value in raw.items()}


def build_bm25(
    corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75
) -> BM25Index:
    """One pass over the token lists: counts per chunk, lengths, mean length, idf."""
    term_frequencies = tuple(dict(Counter(tokens)) for tokens in corpus_tokens)
    lengths = np.array([len(tokens) for tokens in corpus_tokens])
    average_length = sum(len(tokens) for tokens in corpus_tokens) / len(corpus_tokens)
    idf = okapi_idf(document_frequencies(term_frequencies), len(corpus_tokens))
    return BM25Index(term_frequencies, lengths, average_length, idf, k1, b)


def bm25_scores(index: BM25Index, query_tokens: list[str]) -> np.ndarray:
    """score(q, d) = sum over t in q of idf(t) f(k1+1) / (f + k1(1 - b + b|d|/avgdl)),
    f the count of t in d. One vector over all chunks per query token, summed.
    """
    length_norm = index.k1 * (
        1 - index.b + index.b * index.lengths / index.average_length
    )

    def contribution(token: str) -> np.ndarray:
        counts = np.array([chunk.get(token) or 0 for chunk in index.term_frequencies])
        idf = index.idf.get(token) or 0
        return idf * (counts * (index.k1 + 1) / (counts + length_norm))

    no_match = np.zeros(len(index.lengths))
    return functools.reduce(operator.add, map(contribution, query_tokens), no_match)


def save_bm25(index: BM25Index, path: Path) -> None:
    joblib.dump(index._asdict(), path, compress=3)


def load_bm25(path: Path) -> BM25Index:
    return BM25Index(**joblib.load(path))


def build_indexes(dense_model_name: str = DEFAULT_DENSE_MODEL) -> None:
    """Fit and save the TF-IDF index, the BM25 index and the dense embeddings."""
    chunks = load_chunks()
    texts = chunks["retrieval_text"].astype(str).tolist()

    tfidf = build_tfidf(texts)
    save_tfidf(tfidf, PATHS.models)
    print(f"TF-IDF index: {tfidf.matrix.shape}")

    corpus_tokens = [
        tokenize_for_bm25(text) for text in tqdm(texts, desc="BM25 tokens")
    ]
    bm25 = build_bm25(corpus_tokens, k1=1.5, b=0.75)
    save_bm25(bm25, PATHS.models / "bm25_index.joblib")
    print(f"BM25 index: {len(bm25.lengths)} chunks, {len(bm25.idf)} terms")

    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dense_model = SentenceTransformer(dense_model_name, device=device)
    embeddings = dense_model.encode(
        texts,
        batch_size=64 if device == "cuda" else 32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")
    np.save(PATHS.models / "bge_dense_embeddings.npy", embeddings)
    (PATHS.models / "dense_model_name.txt").write_text(
        dense_model_name, encoding="utf-8"
    )
    print(
        f"Dense embeddings: {embeddings.shape[0]} unit vectors of {embeddings.shape[1]}"
    )
