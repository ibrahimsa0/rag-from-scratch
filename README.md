# rag-from-scratch

A small question-answering RAG (Retrieval-Augmented Generation) system over your own documents, **written from scratch**.

> The goal is not just a working demo, but **measuring how well the system performs with numbers** (hit@k, MRR, "I don't know" test).

---

## What is RAG?

LLMs don't know your company's leave policy. The solution: before asking the LLM, **find the relevant document chunks** and give them to it along with the question.

```text
 Documents ─► Chunking ─► Embedding ─► Index ─► Search ─► LLM + sources
 (.md .txt    (split)     (turn into   (save)   (k most     (answer with
  .pdf)                    vectors)             relevant    citations
                                                chunks)     like "[1]")
```

What happens when a question is asked:

1. The question is also turned into a vector.
2. The chunks in the index are scored in two ways: **semantic similarity** (vector) and **keywords** (BM25).
3. The two rankings are merged (hybrid search) and the best `k` chunks are selected.
4. The chunks and the question are given to the LLM, which answers using only these and cites sources with `[1]`, `[2]`.
5. If the chunks are irrelevant, the system doesn't make things up: it says **"I don't know"**.

---

Note: Sample documents are in Turkish; all queries against this dataset should be in Turkish as well.

## Quick start

The sample documents are in Turkish, so the example questions are in Turkish too.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt

python main.py index
python main.py ask "Haftada kaç gün evden çalışabilirim?"   # How many days a week can I work from home?
python main.py chat
python main.py eval
```

Sample output:

```text
Cevap (extractive): Çalışanlar haftada en fazla 2 gün uzaktan çalışabilir. [1]

Kaynaklar:
  [1] uzaktan_calisma.md › Uzaktan Çalışma Politikası › Genel kural  (vektör=0.27, bm25=5.2)
  ...
```

In English: *"Answer (extractive): Employees can work remotely at most 2 days a week. [1]"*, followed by the list of sources (here, the "General rule" section of the Remote Work Policy).

### Optional: generating answers with an LLM

If there is no API key, or `--no-llm` is passed, the system runs in **`extractive` mode**: without using an LLM, it picks the sentence from the chunks that overlaps most with the question and shows it with its source number.

For generative LLM answers, you only need to set a Groq API key (the `groq` package is optional; if it isn't installed, the system connects to the REST API directly using `urllib` from the standard library):

```bash
pip install groq
export GROQ_API_KEY="gsk_..."        # Windows (PowerShell): $env:GROQ_API_KEY="gsk_..."
export RAG_MODEL="qwen/qwen3.8-27b"  # Default model

python main.py ask "Kayıp laptop için kime haber vermeliyim?"   # Who should I notify about a lost laptop?
```

### Optional: semantic embeddings

```bash
pip install sentence-transformers
python main.py --embedder st index
python main.py --embedder st eval
```

## Folder structure

```text
rag-from-scratch/
├── main.py                 # Command line: index | chunks | ask | chat | eval
├── rag/
│   ├── loader.py           # 1. Read documents (.md/.txt/.pdf)
│   ├── chunking.py         # 2. Split into chunks (heading + paragraph + overlap)
│   ├── embeddings.py       # 3. Text → vector (TF-IDF or sentence-transformers)
│   ├── index.py            # 4-5. Save/load index + BM25 + vector + hybrid (RRF) search
│   ├── generate.py         # 6. Generate answer + cite sources + "I don't know"
│   ├── evaluate.py         # 7. Measure: hit@k, MRR, abstain
│   └── text.py             # Turkish lowercasing, stopwords, stemming
├── data/
│   ├── docs/               # Sample documents go here
│   └── eval_set.json       # Test questions and expected answers
├── tests/test_rag.py       # Unit tests
└── index/                  # Created by `main.py index`
```

## Commands and settings

| Command | What does it do? |
|---|---|
| `python main.py index` | Reads, chunks and vectorizes documents, then saves them to `index/` |
| `python main.py chunks` | Prints the chunks to the screen |
| `python main.py ask "question"` | Asks a single question and shows the answer + sources |
| `python main.py chat` | Continuous question-answering |
| `python main.py eval` | Runs measurements on the test set |

| Setting | Default | Meaning |
|---|---|---|
| `--docs` | `data/docs` | Document folder |
| `--max-chars` | `400` | Approximate maximum characters per chunk |
| `--overlap` | `60` | Overlap between consecutive chunks |
| `--k` | `3` | Number of chunks to retrieve |
| `--mode` | `hybrid` | `vector`, `bm25` or `hybrid` |
| `--embedder` | `tfidf` | `tfidf` or `st` |
| `--no-llm` | off | Don't use the LLM even if an API key is set |

## Evaluation results

`python main.py eval` (12 questions: 10 answerable, 2 not covered by the documents; `k=3`):

| Embedder | `max-chars` | Search mode | hit@3 | MRR | "I don't know" (hybrid) |
|---|---|---|---|---|---|
| `tfidf` | `400` | vector | 0.90 | 0.90 | — |
| `tfidf` | `400` | bm25 | 0.90 | 0.90 | — |
| `tfidf` | `400` | hybrid | 0.90 | 0.90 | 1/2 correctly refused, 9/10 answered |
| `st` | `400` | vector | 0.90 | 0.85 | — |
| `st` | `400` | bm25 | 0.90 | 0.90 | — |
| `st` | `400` | hybrid | 1.00 | 0.95 | 1/2 correctly refused, 9/10 answered |
| `st` | `150` | vector | 0.90 | 0.85 | — |
| `st` | `150` | bm25 | 0.90 | 0.85 | — |
| `st` | `150` | hybrid | 1.00 | 1.00 | 0/2 correctly refused, 9/10 answered |

**What the results show:**
- In `tfidf` mode, the question *"Laptopumu kaybettim, kime haber vermeliyim?"* ("I lost my laptop, who should I notify?") was missed because the document says "dizüstü bilgisayar" (the Turkish term for a laptop) instead of "laptop". With `--embedder st` in `hybrid` mode, the question was caught and `hit@3` rose to `1.00`.
- With `--max-chars 150`, the number of chunks went from 16 to 31 and `MRR` rose to `1.00`. However, because there were more chunks, the out-of-scope questions passed the threshold and `0/2` were refused. This shows the trade-off between retrieval accuracy (`MRR`/`hit@k`) and the "I don't know" threshold (`min_score`).
- With the LLM layer enabled, out-of-scope questions received an "I don't know" answer end to end `2/2` times.
- Since the 12-question set is small, the results should be treated as indicative; the thresholds should be recalibrated with a larger test set.

## Tests

```bash
pip install pytest && pytest -q
```

`test_retrieval_quality_regression` fails if the evaluation score drops below a certain level. This is how you can tell whether a change to the chunking or search code has broken something.
