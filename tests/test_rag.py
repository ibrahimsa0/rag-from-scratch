import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.chunking import chunk_documents, chunk_text, split_sections
from rag.evaluate import evaluate_retrieval, load_eval_set
from rag.index import BM25, Index
from rag.loader import load_documents
from rag.text import tokenize, turkish_lower


def _index():
    docs_path = str(ROOT / "data/docs")
    docs = load_documents(docs_path)
    chunks = chunk_documents(docs)
    return Index.build(chunks, "tfidf")


def test_turkish_lower():
    result = turkish_lower("IŞIK İZİN")
    assert result == "ışık izin"


def test_tokenize_drops_stopwords_and_stems():
    tokens = tokenize("İzinlerin ne kadar?")
    assert tokens == ["izinl"]


def test_sections_split_on_headings():
    text = "# Başlık\n\n## A\naaa\n\n## B\nbbb"
    secs = split_sections(text)
    expected = [("Başlık › A", "aaa"), ("Başlık › B", "bbb")]
    assert secs == expected


def test_chunks_respect_max_chars_and_overlap():
    paragraphs = []
    for i in range(6):
        p = f"Paragraf {i}. " + ("kelime " * 20)
        paragraphs.append(p)
    text = "\n\n".join(paragraphs)

    chunks = chunk_text(text, max_chars=300, overlap=40)
    assert len(chunks) > 1

    max_allowed = 300 + 40 + 2
    for c in chunks:
        assert len(c) <= max_allowed

    tail_words = chunks[0][-20:].strip().split()
    last_word = tail_words[-1]
    assert last_word in chunks[1]  # örtüşme var


def test_long_single_sentence_is_hard_split():
    long_text = "a" * 350
    chunks = chunk_text(long_text, max_chars=100, overlap=0)
    for c in chunks:
        assert len(c) <= 100


def test_bm25_prefers_matching_chunk():
    corpus = ["kedi süt içer", "köpek kemik yer"]
    bm = BM25().fit(corpus)
    scores = bm.scores("kedi")
    assert scores[0] > scores[1]


def test_index_save_load_roundtrip(tmp_path=None):
    idx = _index()
    with tempfile.TemporaryDirectory() as temp_dir:
        idx.save(temp_dir)
        idx2 = Index.load(temp_dir)

    q = "Haftada kaç gün evden çalışabilirim?"
    hits1 = idx.search(q)
    hits2 = idx2.search(q)
    assert hits1[0].chunk["id"] == hits2[0].chunk["id"]


def test_retrieval_quality_regression():
    idx = _index()
    eval_path = str(ROOT / "data/eval_set.json")
    eval_items = load_eval_set(eval_path)
    report = evaluate_retrieval(idx, eval_items, k=3)
    hybrid_hit = report["hybrid"]["hit@k"]
    assert hybrid_hit >= 0.8  # düşerse bir şeyi bozdun demektir


if __name__ == "__main__":
    items = list(globals().items())
    for name, fn in items:
        if name.startswith("test_"):
            fn()
            print("ok ", name)