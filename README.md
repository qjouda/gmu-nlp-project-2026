# MasonRAG — Team 1

**Course:** AIT 626-001, Natural Language Processing: Theory and Practice, Fall 2026
**Instructor:** Dr. Duoduo (Lindi) Liao
**Team 1:** Joy Donald Singavarapu and Qusai Jouda

MasonRAG answers questions about the official George Mason University catalog
(https://catalog.gmu.edu/) and cites the catalog page each answer comes from. It
indexes a 750-page snapshot of the catalog (171 course-subject pages, 572 program
pages, the seven academic policies AP.1–AP.7), compares four retrievers (TF-IDF,
BM25, dense BGE-small, and a BM25 + dense hybrid fused with reciprocal rank fusion),
answers course-credit, prerequisite and program-total questions from facts parsed
out of the catalog text, sends the remaining questions with their retrieved passages
to a local Llama 3.2 1B model through Ollama, and refuses questions whose top dense
score falls below a threshold tuned on a development split or that name a course the
catalog does not list.

## Results

All numbers below are read from `outputs/`, which the commands in
*Reproduce the numbers* regenerate. Metrics use the 80 held-out test questions only
(60 answerable, 20 unanswerable); the 20 development questions were used for the
abstention threshold.

Retrieval, 60 answerable test questions (`outputs/retrieval_summary.csv`):

| Retriever | Recall@3 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|
| Dense (bge-small-en-v1.5, numpy inner product) | 0.933 | 0.933 | 0.933 | 0.875 |
| Hybrid (BM25 + dense, RRF k = 60) | 0.917 | 0.933 | 0.950 | 0.839 |
| TF-IDF cosine | 0.800 | 0.917 | 0.950 | 0.668 |
| BM25 | 0.750 | 0.867 | 0.950 | 0.676 |

Answers (`outputs/generation_summary.csv`, from `outputs/rag_answer_evaluation.csv`):

| Question type | n | Token F1 | Exact match | Citation accuracy | False refusals | Answered by |
|---|---|---|---|---|---|---|
| Course credits | 20 | 1.000 | 1.000 | 1.000 | 0 | catalog fact |
| Program total credits | 20 | 1.000 | 1.000 | 1.000 | 0 | catalog fact |
| Policy (AP.1–AP.7) | 20 | 0.167 | 0.000 | 0.700 | 5 | model (15), refused (5) |
| All answerable | 60 | 0.722 | 0.667 | 0.900 | 5 (0.083) | |
| Unanswerable | 20 | | | | refusal recall 1.000 | gate (20) |

Abstention threshold (`outputs/abstention_threshold.json`): top-1 dense cosine
≥ 0.7108, chosen on the 20 development questions (balanced accuracy 0.933).

What the table says: the 40 course and program questions are answered exactly by
the structured lookups, without the language model. The policy questions are the
hard part: 15 reach the 1B model and score a mean token F1 of 0.167 against
reference passages of 13 to 60 words (mean 45), and 5 are refused because their dense confidence
(0.686–0.706) sits just under the threshold. The 20 out-of-scope questions are all
refused.

## Setup

Python 3.11 (everything here was run with Python 3.11.0 on macOS; a Python 3.15
environment crashed inside torch). A clean install on 2026-12-04 resolved to
pandas 3.1.2, numpy 2.4.6, torch 2.15.0 and sentence-transformers 6.3.0, and
reproduced every number below. TF-IDF, BM25, rank fusion and the dense search
are implemented in `indexes.py` and `retrieval.py`; the only learned component
is the embedding model.

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The language model is only needed for questions whose answer is not already in
`outputs/llm_cache.jsonl`. The cache holds every response used for the reported
numbers, so the evaluation replays without Ollama. For new questions and the live
demo:

```bash
ollama serve                       # in another terminal, if it is not running
ollama pull hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF:latest
```

## Run

Ask one question from the command line:

```text
$ python masonrag.py ask "How many credits is AIT 626?"
Answer: AIT 626 (Natural Language Processing: Theory and Practice) is 3 credits.
SOURCE 1: https://catalog.gmu.edu/courses/ait/
SOURCE 2: https://catalog.gmu.edu/colleges-schools/engineering-computing/school-computing/information-sciences-technology/applied-information-technology-ms/
Dense confidence: 0.7145 (threshold 0.7108)
Route: catalog fact
Source 1: Applied Information Technology (AIT) — https://catalog.gmu.edu/courses/ait/
Source 2: Applied Information Technology, MS — https://catalog.gmu.edu/colleges-schools/...

$ python masonrag.py ask "How many credits is AIT 999?"
Answer: This information is not covered in the available GMU catalog.
Dense confidence: 0.7330 (threshold 0.7108)
Route: course code not in catalog: AIT 999
```

The first `ask` downloads the embedding model `BAAI/bge-small-en-v1.5` (about
130 MB) from the Hugging Face Hub, so the first run needs internet access and
about a minute; later runs are offline.

`Route` names the branch of `MasonRAG.answer()` that produced the answer:
`course code not in catalog`, `catalog fact`, `confidence below threshold`,
`grounded generation`, or `model found no answer in the passages`.

Web interface (the one used in the presentation demo):

```bash
streamlit run app.py
```

Tests (19: 17 on the pure functions, 2 that load the saved indexes):

```bash
python -m pytest -q
```

## Reproduce the numbers

With the packaged data, indexes and cache, these three commands rewrite `outputs/`:

```bash
python masonrag.py evaluate        # retrieval_evaluation.csv, retrieval_summary.csv
python masonrag.py calibrate       # abstention_threshold.json, abstention_development_scores.csv
python masonrag.py generate-eval   # rag_answer_evaluation.csv, generation_summary.csv
```

To rebuild everything from the live catalog instead (the counts may change when
the catalog changes):

```bash
python masonrag.py crawl           # 750 pages at a 0.5 s delay, about ten minutes
python masonrag.py prepare         # master page table and 300-token chunks
python masonrag.py build-indexes   # TF-IDF, BM25, dense embeddings (embeds 10,753 chunks on CPU)
python masonrag.py make-gold       # a fresh 100-question draft; the shipped gold set is the reviewed one
python masonrag.py status          # which artifacts exist
```

Generation is deterministic (temperature 0, seed 42, `num_predict` 96) and every
model response is cached by the SHA-256 of model name + prompt in
`outputs/llm_cache.jsonl`.

## Dataset

Snapshot of https://catalog.gmu.edu/ crawled on 2026-12-01.

| Path | Content |
|---|---|
| `data/raw/*_urls.csv` | the discovered course-subject, program and policy URLs |
| `data/raw/gmu_{course,program,policy}_pages.{jsonl,csv}` | cleaned page text with title, URL, crawl date and text hash |
| `data/processed/gmu_catalog_master_pages.{jsonl,csv}` | 750 unique pages (171 course, 572 program, 7 policy) |
| `data/processed/gmu_catalog_chunks_300.{jsonl,csv}` | 10,753 chunks of 300 cl100k tokens with 50-token overlap; each chunk carries its page title and URL |
| `models/` | TF-IDF vocabulary, idf and matrix; BM25 index; the 10,753 unit BGE-small embeddings as a numpy array |
| `data/gold_questions.csv` | 100 questions: 25 course, 25 program, 25 policy, 25 unanswerable; 20 development / 80 test |

Gold set columns: `question_id, question, reference_answer, source_url,
question_type, answerable, created_by, verified_by, split`. The draft was generated
from the catalog text by `make-gold`, and the team checked every answer and source
URL by hand.

## How it works

One module per pipeline stage, listed in the order the data flows.

| File | Content |
|---|---|
| `config.py` | paths, constants, shared text helpers |
| `crawl.py` | catalog crawl and HTML cleaning |
| `chunking.py` | master page table and token chunking |
| `indexes.py` | TF-IDF and BM25 implemented from their formulas; dense embeddings and inner-product search |
| `facts.py` | structured catalog facts: course credits, prerequisites, program totals, unknown-course check |
| `retrieval.py` | retrieval engine: four retrievers, reciprocal rank fusion, `answer()` |
| `generation.py` | grounded prompt, cached Ollama generation, citations |
| `gold.py` | gold question set |
| `evaluation.py` | retrieval evaluation and abstention calibration |
| `scoring.py` | answer scoring: token F1, exact match, citation accuracy, refusals |
| `masonrag.py` | status, validation, packaging, command line |
| `app.py` | Streamlit interface |
| `test_masonrag.py` | tests |

`MasonRAG.answer()` runs in this order: a course code the catalog does not list
→ refuse; a structured fact applies → exact answer with the fact's page cited
first; top-1 dense score below the threshold → refuse; otherwise the hybrid top-5
passages go to the model, and the program attaches the source URLs.

## Limitations

- The policy questions expose the 1B model: it tends to return a heading instead
  of the rule (for "What does AP.3 say about graduate grading?" it answers "The
  university-wide system for undergraduate grading is as follows:"). A larger
  model or a passage-extraction step is the obvious next change.
- Five answerable policy questions are refused by the gate. The threshold was tuned
  on only 20 development questions, so it is coarse.
- Five of the 25 policy questions were generated with the placeholder topic
  "this policy" (their AP section had no heading text); they were kept as reviewed.
- The system covers the 2026-12-01 catalog snapshot, not live schedules, seats,
  accounts or advising.
- TF-IDF caps the vocabulary at 120,000 terms; ties among rare bigrams at the cap
  are broken alphabetically, which is why its Recall@3 (0.800) differs slightly from
  the scikit-learn index of the first submission (0.783). Nothing downstream uses
  TF-IDF, so no answer changed.

## References

1. George Mason University. (2026). *University Catalog 2026–2027*. https://catalog.gmu.edu/
2. Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. *Foundations and Trends in Information Retrieval, 3*(4), 333–389. Okapi BM25 is implemented in `indexes.py` (`build_bm25`, `bm25_scores`).
3. Xiao, S., Liu, Z., Zhang, P., & Muennighoff, N. (2023). C-Pack: Packaged resources to advance general Chinese embedding. arXiv:2309.07597. Model `BAAI/bge-small-en-v1.5`.
4. Reimers, N., & Gurevych, I. (2019). Sentence-BERT. *EMNLP 2019*. Library `sentence-transformers`.
6. Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. *SIGIR 2009*, 758–759.
7. Lewis, P., et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *NeurIPS 33*, 9459–9474.
8. Rajpurkar, P., Zhang, J., Lopyrev, K., & Liang, P. (2016). SQuAD: 100,000+ questions for machine comprehension of text. *EMNLP 2016*. Token F1 and exact match.
9. Meta. (2024). *Llama 3.2 model card*. https://github.com/meta-llama/llama-models. Served by Ollama (https://ollama.com/) as `hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF`.
10. The English stop-word list in `indexes.py` is the one distributed with scikit-learn (Pedregosa et al., 2011), which derives from the Glasgow Information Retrieval Group list.
11. OpenAI. *tiktoken*, the `cl100k_base` tokenizer used for chunking. https://github.com/openai/tiktoken
12. Richardson, L. *Beautiful Soup* with the `lxml` parser (crawl and HTML cleaning); Streamlit (`app.py`); pandas, NumPy and SciPy (tables, matrices); `joblib` (saved models); `tqdm` (progress). Versions in `requirements.txt`.
