"""Smoke tests for masonrag.py. Run `python -m pytest -q` in this folder.

The pure functions are tested on small hand-made inputs. The last two tests load the saved
indexes and are skipped when `build-indexes` has not been run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import chunking
import config
import evaluation
import facts
import generation
import indexes
import retrieval
import scoring

COURSE_PAGE = """Information Technology (AIT)
AIT 626:
Natural Language Processing: Theory and Practice.
3 credits.
Covers theory and practice of NLP.
Recommended Prerequisite: AIT 580 or equivalent.
Registration Restrictions: Enrollment limited to students with a class of Graduate.
Schedule Type: Lecture
AIT 999:
Placeholder Course.
Offered occasionally.
"""
PROGRAM_PAGE = "Applied Information Technology, MS\nOverview text.\nDegree Requirements\nTotal credits: 30\nCore courses follow."
MASTER = pd.DataFrame(
    [
        {
            "page_type": "course",
            "title": "AIT",
            "url": "https://catalog.gmu.edu/courses/ait/",
            "body_text": COURSE_PAGE,
        },
        {
            "page_type": "program",
            "title": "Applied Information Technology, MS",
            "url": "https://catalog.gmu.edu/p/ait-ms/",
            "body_text": PROGRAM_PAGE,
        },
    ]
)


@pytest.fixture
def small_catalog(monkeypatch):
    entries = facts.course_entries(MASTER)
    programs = tuple(
        (alias, fact)
        for fact in facts.program_totals(MASTER)
        for alias in facts.program_title_aliases(fact["title"])
    )
    monkeypatch.setattr(
        facts, "catalog_facts", lambda: facts.CatalogFacts(entries, programs)
    )


def test_token_chunker_windows_overlap():
    chunks = chunking.token_chunker("word " * 700, chunk_size=300, overlap=50)
    assert [c["start_token"] for c in chunks] == [0, 250, 500]
    assert max(c["token_count"] for c in chunks) <= 300
    assert chunking.token_chunker("   ") == []
    with pytest.raises(ValueError):
        chunking.token_chunker("text", chunk_size=50, overlap=50)


def test_bm25_tokens_keep_course_codes_as_one_token():
    tokens = indexes.tokenize_for_bm25("What are the prerequisites of AIT 626?")
    assert "ait_626" in tokens and "the" not in tokens


def test_course_entries_parse_title_credits_and_prerequisite_fields():
    entries = facts.course_entries(MASTER)
    assert (
        entries["AIT 626"]["title"]
        == "Natural Language Processing: Theory and Practice"
    )
    assert entries["AIT 626"]["credits"] == "3"
    assert entries["AIT 626"]["required"] == ""
    assert entries["AIT 626"]["recommended"] == "AIT 580 or equivalent."
    assert entries["AIT 626"]["restriction"].startswith("Enrollment limited")
    assert entries["AIT 999"]["credits"] == ""


def test_program_totals_and_aliases():
    [fact] = facts.program_totals(MASTER)
    assert fact["credits"] == "30"
    assert " ms in applied information technology " in facts.program_title_aliases(
        fact["title"]
    )


def test_catalog_lookups_route_each_question_type(small_catalog):
    assert facts.catalog_fact("How many credits is AIT 626?").answer == (
        "AIT 626 (Natural Language Processing: Theory and Practice) is 3 credits."
    )
    prereq = facts.catalog_fact("What do I need before taking AIT 626?")
    assert (
        "no required prerequisite is listed" in prereq.answer
        and "Recommended prerequisite" in prereq.answer
    )
    program = facts.catalog_fact(
        "How many credits does the Applied Information Technology, MS require?"
    )
    assert (
        program.answer
        == "Applied Information Technology, MS requires 30 total credits."
    )
    assert facts.catalog_fact("Who teaches AIT 626?") is None
    assert (
        facts.catalog_fact("How many credits is AIT 999?") is None
    )  # listed, but no credit line


def test_unknown_course_codes_only_flags_listed_subjects(small_catalog):
    assert facts.unknown_course_codes("How many credits is AIT 700?") == ["AIT 700"]
    assert facts.unknown_course_codes("How many credits is AIT 626?") == []
    assert facts.unknown_course_codes("How many credits is ZZZ 100?") == []


def test_word_subjects_are_course_codes_only_in_capitals(monkeypatch):
    entries = {**facts.course_entries(MASTER), "OR 690": {"credits": "3"}}
    monkeypatch.setattr(facts, "catalog_facts", lambda: facts.CatalogFacts(entries, ()))
    assert facts.unknown_course_codes("Is AIT 626 3 credits or 400?") == []
    assert facts.unknown_course_codes("How many credits is OR 400?") == ["OR 400"]


def test_a_refused_answerable_question_scores_zero():
    row = pd.Series(
        {
            "question_id": "Q1",
            "question": "What does AP.3 say?",
            "question_type": "policy",
            "reference_answer": "This is the grading information in the catalog.",
            "source_url": "https://catalog.gmu.edu/policies/academic/grading/",
            "answerable": True,
        }
    )
    refused = {
        "answer": config.REFUSAL_TEXT,
        "refused": True,
        "confidence": 0.7,
        "sources": [],
        "reason": "confidence below threshold",
    }
    assert scoring.token_f1(config.REFUSAL_TEXT, row.reference_answer) > 0
    assert scoring.score_answer(row, refused, 0.71)["token_f1"] == 0.0


def test_reciprocal_rank_fusion_rewards_agreement():
    bm25 = pd.DataFrame(
        {"rank": [1, 2, 3], "bm25_score": [9.0, 8.0, 7.0], "chunk_id": ["a", "b", "c"]}
    )
    dense = pd.DataFrame(
        {"rank": [1, 2, 3], "dense_score": [0.9, 0.8, 0.7], "chunk_id": ["b", "d", "a"]}
    )
    fused = retrieval.reciprocal_rank_fusion(
        {"bm25": bm25, "dense": dense}, constant=60
    )
    assert fused["chunk_id"].tolist()[:2] == ["b", "a"]  # in both lists
    assert fused.set_index("chunk_id").loc["b", "rrf_score"] == pytest.approx(
        1 / 62 + 1 / 61
    )
    assert fused.set_index("chunk_id").loc["c", "rrf_score"] == pytest.approx(1 / 63)
    assert pd.isna(fused.set_index("chunk_id").loc["c", "dense_rank"])


def test_citations_lead_with_the_fact_page():
    fact = facts.Fact(
        "AIT 626 is 3 credits.",
        "https://catalog.gmu.edu/courses/ait/",
        "Official GMU course catalog",
    )
    sources = [
        {"title": "Other", "url": "https://catalog.gmu.edu/p/x/"},
        {"title": "AIT", "url": "https://catalog.gmu.edu/courses/ait/"},
    ]
    cited = generation.cite_first(fact, sources)
    assert [s["title"] for s in cited] == ["AIT", "Other"]
    assert generation.with_citations("Answer.", cited).splitlines() == [
        "Answer.",
        "SOURCE 1: https://catalog.gmu.edu/courses/ait/",
        "SOURCE 2: https://catalog.gmu.edu/p/x/",
    ]


def test_answer_scoring_helpers():
    assert (
        generation.answer_text_only(
            "ANSWER: AIT 626 is 3 credits.\nSOURCE 1: https://x.y/"
        )
        == "AIT 626 is 3 credits."
    )
    assert scoring.token_f1("AIT 626 is 3 credits", "AIT 626 is 3 credits.") == 1.0
    assert scoring.token_f1("completely different", "AIT 626 is 3 credits.") == 0.0
    assert scoring.token_f1("3 credits", "AIT 626 is 3 credits") == pytest.approx(
        2 * 1.0 * 0.4 / 1.4
    )
    assert generation.refuses(
        "  This information is NOT covered in the available GMU catalog. "
    )


def test_gold_rank_and_metrics():
    results = pd.DataFrame(
        {"rank": [1, 2, 3], "url": ["https://a/", "https://b/", "https://c/"]}
    )
    assert evaluation.gold_rank(results, "https://B") == 2
    assert evaluation.gold_rank(results, "https://z/") == 0
    assert evaluation.rank_metrics(2) == {
        "gold_rank": 2,
        "recall_at_3": 1,
        "recall_at_5": 1,
        "recall_at_10": 1,
        "reciprocal_rank": 0.5,
    }


def test_gate_quality_balanced_accuracy():
    scored = pd.DataFrame(
        {"score": [0.9, 0.8, 0.6, 0.5], "answerable": [True, True, False, False]}
    )
    assert evaluation.gate_quality(scored, 0.7) == (1.0, 1.0, 1.0, 0.7)
    assert evaluation.gate_quality(scored, 0.55)[0] == 0.75


indexes_present = pytest.mark.skipif(
    not (config.PATHS.models / "bge_dense_embeddings.npy").exists(),
    reason="run `python masonrag.py build-indexes` first",
)


@pytest.fixture(scope="module")
def engine():
    return retrieval.MasonRAG()


@indexes_present
def test_hybrid_search_returns_ranked_catalog_chunks(engine):
    results = engine.search_hybrid("How many credits is AIT 626?", top_k=5)
    assert results["rank"].tolist() == [1, 2, 3, 4, 5]
    assert results["url"].str.startswith("https://catalog.gmu.edu/").all()
    assert results["rrf_score"].is_monotonic_decreasing


@indexes_present
def test_ask_course_credits_without_the_model(engine):
    result = engine.answer(
        "How many credits is AIT 626?", threshold=1.0
    )  # threshold 1.0 would refuse everything else
    assert result["answer"].startswith(
        "AIT 626 (Natural Language Processing: Theory and Practice) is 3 credits."
    )
    assert result["sources"][0]["url"] == "https://catalog.gmu.edu/courses/ait/"
    assert result["reason"] == "catalog fact"
    assert engine.answer("How many credits is AIT 999?")["reason"].startswith(
        "course code not in catalog"
    )


def test_bm25_matches_the_okapi_formula():
    import math

    corpus = [["ait", "nlp", "credits"], ["ait", "ait", "nlp"], ["policy"]]
    index = indexes.build_bm25(corpus, k1=1.5, b=0.75)
    n_docs, avgdl = 3, 7 / 3
    assert index.average_length == pytest.approx(avgdl)
    assert index.idf["policy"] == pytest.approx(
        math.log(3 - 1 + 0.5) - math.log(1 + 0.5)
    )
    # "ait" and "nlp" appear in 2 of 3 chunks: raw idf log(1.5) - log(2.5) < 0, floored
    raw = {
        w: math.log(n_docs - c + 0.5) - math.log(c + 0.5)
        for w, c in {"ait": 2, "nlp": 2, "credits": 1, "policy": 1}.items()
    }
    floor = 0.25 * sum(raw.values()) / 4
    assert index.idf["ait"] == pytest.approx(floor)

    def expected(token, doc):
        f = corpus[doc].count(token)
        return (
            index.idf[token]
            * f
            * 2.5
            / (f + 1.5 * (1 - 0.75 + 0.75 * len(corpus[doc]) / avgdl))
        )

    scores = indexes.bm25_scores(index, ["ait", "credits"])
    assert scores == pytest.approx(
        [expected("ait", i) + expected("credits", i) for i in range(3)]
    )
    assert (
        scores[2] == 0.0 and scores[0] > scores[1]
    )  # "credits" only in chunk 0; chunk 2 matches nothing
    assert indexes.bm25_scores(index, ["unseen"]).tolist() == [0.0, 0.0, 0.0]


def test_tfidf_matches_the_formula():
    import math

    texts = ["ait nlp credits", "ait ait nlp", "policy grading", "nlp policy"]
    term_lists = [indexes.tfidf_terms(text) for text in texts]
    vocabulary = indexes.tfidf_vocabulary(
        term_lists, min_df=1, max_df=1.0, max_features=100
    )
    assert (
        "ait nlp" in vocabulary and "ait ait" in vocabulary
    )  # bigrams follow the unigrams
    idf = indexes.smoothed_idf(term_lists, vocabulary)
    n_docs = 4
    assert idf[vocabulary["nlp"]] == pytest.approx(math.log((n_docs + 1) / (3 + 1)) + 1)
    assert idf[vocabulary["grading"]] == pytest.approx(
        math.log((n_docs + 1) / (1 + 1)) + 1
    )
    index = indexes.TfidfIndex(vocabulary, idf, None)
    vector = indexes.tfidf_vector(index, "ait ait nlp")
    assert np.linalg.norm(vector) == pytest.approx(1.0)
    weight_ait = (1 + math.log(2)) * idf[vocabulary["ait"]]
    weight_nlp = (1 + math.log(1)) * idf[vocabulary["nlp"]]
    weight_bigram = idf[vocabulary["ait ait"]] + 0  # appears once in this text
    norm = math.sqrt(
        weight_ait**2
        + weight_nlp**2
        + weight_bigram**2
        + idf[vocabulary["ait nlp"]] ** 2
    )
    assert vector[vocabulary["ait"]] == pytest.approx(weight_ait / norm, rel=1e-6)
    assert indexes.tfidf_vector(index, "unseen words only").sum() == 0.0


def test_tfidf_cap_keeps_the_most_frequent_terms_then_alphabetical():
    term_lists = [["b", "a", "c"], ["b", "a", "d"], ["b", "z"]]
    vocabulary = indexes.tfidf_vocabulary(
        term_lists, min_df=1, max_df=1.0, max_features=2
    )
    assert list(vocabulary) == [
        "a",
        "b",
    ]  # b (3) and then a (2) before c, d, z (1 each)


def test_dense_scores_are_inner_products():
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=np.float32)
    query = np.array([0.6, 0.8], dtype=np.float32)
    assert indexes.dense_scores(embeddings, query).tolist() == pytest.approx(
        [0.6, 0.8, 1.0]
    )
