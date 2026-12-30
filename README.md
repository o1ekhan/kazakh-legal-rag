# Kazakh-Russian Legal RAG

A bilingual (Russian and Kazakh) question-answering assistant over the legislation of Kazakhstan.
Ask in either language and get an answer built only from the text of the law, with a link to the
exact article and paragraph.

> **Not legal advice.** This is a portfolio project over a snapshot of the law. Always check the
> official text. Source of the texts: НЦПС «Әділет», [adilet.zan.kz](https://adilet.zan.kz).

## What it does

- **Corpus from the official source.** Labour Code, Tax Code and Civil Code (General Part) in both
  languages: 10,190 paragraphs, one chunk per paragraph (пункт / тармақ).
- **Hybrid retrieval.** multilingual-e5 vectors in Zilliz Cloud and BM25, merged with reciprocal
  rank fusion and re-ranked by bge-reranker-v2-m3. Filters by code and language.
- **Whole articles as context.** Search works on paragraphs, but the LLM also sees the other
  paragraphs of the best articles, where the rates and exceptions often are.
- **Citations that cannot be invented.** The LLM cites source numbers; the program turns them into
  «Трудовой кодекс РК, ст. 76, п. 2» from metadata. An answer without a valid source is refused.
- **An agent** (LangGraph) that rewrites the question in legal terms, picks the code and searches
  again when the sources are weak.
- **An evaluation set** of 100 bilingual questions with a human review step.

## Architecture

```mermaid
flowchart LR
    A[adilet.zan.kz] -->|robots.txt check, cache| B[Parser]
    B -->|one chunk per paragraph| C[(corpus.jsonl)]
    C -->|e5 embeddings| D[(Zilliz Cloud)]
    C --> E[BM25]
    Q[Question] --> P[Agent: rewrite, pick codes]
    Q --> R
    P --> R[Hybrid search + RRF]
    D --> R
    E --> R
    R --> K[Reranker]
    K --> G{Sources sufficient?}
    G -->|no, once| P
    G -->|yes| L[LLM answer]
    L --> V[Citation check]
    V --> U[Answer with links, or refusal]
```

The baseline RAG skips the agent steps and answers after a single search.

## Results

The questions and labels were drafted by an LLM and then reviewed by the author of the project, and
a few search settings were chosen on the same questions. Treat the numbers as a development signal.

| Retrieval mode (90 questions) | Recall@5 | MRR@10 | MRR, Russian | MRR, Kazakh |
|---|---|---|---|---|
| Dense | 0.856 | 0.738 | 0.787 | 0.689 |
| BM25 | 0.511 | 0.353 | 0.314 | 0.392 |
| Hybrid | 0.856 | 0.694 | 0.752 | 0.636 |
| Hybrid + reranker | **0.933** | **0.846** | 0.878 | 0.815 |

| Answers (98 questions, gpt-6-luna) | Baseline RAG | Agent |
|---|---|---|
| Expected article cited (recall) | 0.922 | 0.967 |
| Citation precision | 0.864 | 0.851 |
| Wrongly refused, of 90 answerable | 4 | 0 |
| Correctly refused, of 8 unanswerable | 7 | 6 |
| LLM calls per question | 1 | 3 |

The agent recovers questions the first search misses, at three times the calls; the difference is
only a few questions. Citations are checked by article, not whether the wording is right.
Method, ablations and typical errors: [docs/EVAL.md](docs/EVAL.md) (in Russian).

## Setup

You need Python 3.11 or newer and a free [Zilliz Cloud](https://zilliz.com/cloud) cluster. An API key for any
OpenAI-compatible LLM is optional: without it the app shows the articles it found. A GPU is
optional too; the reranker is used in the app only when there is one. No Docker.

**Windows (PowerShell, Python 3.12)**

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
# fill in .env, then:
powershell -ExecutionPolicy Bypass -File scripts\build_index.ps1
powershell -ExecutionPolicy Bypass -File scripts\run_app.ps1
```

**Linux / macOS**

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # fill it in
python -m legal_rag.fetch && python -m legal_rag.corpus && python -m legal_rag.index
streamlit run streamlit_app.py
```

The project is developed and tested on Windows; the Linux and macOS commands have not been run.
`requirements.txt` holds the exact versions tested on Windows.

| Variable in `.env` | Meaning |
|---|---|
| `MILVUS_URI`, `MILVUS_TOKEN` | Zilliz Cloud endpoint and API key |
| `MILVUS_COLLECTION` | collection name, created on the first run |
| `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` | OpenAI-compatible provider |

## Usage

```text
> python -m legal_rag.search "Можно ли поставить беременную сотрудницу в ночную смену?" --mode rerank
  Трудовой кодекс РК, ст. 76, п. 2. Работа в ночное время

> python -m legal_rag.search "ҚҚС неше пайыз?" --mode rerank
  ҚР Салық кодексі, 503-бап, 1-тармақ. Қосылған құн салығының мөлшерлемелері
```

(Top result only, scores omitted. "ҚҚС" is the Kazakh abbreviation for VAT.)

| Command | Purpose |
|---|---|
| `python -m legal_rag.index` | sync the collection; running it again uploads only changes |
| `python -m legal_rag.search "..." --mode all` | compare retrieval modes |
| `python -m legal_rag.review export` / `import` | review the evaluation labels |
| `python -m legal_rag.evaluate` | Recall@k and MRR on reviewed questions |
| `python -m legal_rag.evaluate_answers` | baseline against agent (calls the LLM) |
| `python -m pytest -q` | tests; they need no network |

On Windows, run these with `.venv\Scripts\python.exe -X utf8`.

## Limitations

- Three codes only, as of the editions downloaded; there are no automatic updates.
- Editorial notes are removed, including notes about provisions that take effect later.
- A citation shows where the answer comes from; it does not prove the wording is right.
- Retrieval is weaker in Kazakh than in Russian.

## Data access

The fetcher checks robots.txt, waits between requests, caches every response and stops at the
first refusal. It requests six documents in total. The full texts are not in this repository; the
evaluation files and test fixtures contain short excerpts.
The site forbids crawling for model training, so do not use this corpus for that.
