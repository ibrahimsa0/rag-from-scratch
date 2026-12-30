import argparse
import sys

from rag import generate
from rag.chunking import chunk_documents
from rag.evaluate import evaluate_abstain, evaluate_answers, evaluate_retrieval, load_eval_set
from rag.index import Index
from rag.loader import load_documents

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def cmd_index(a):
    docs = load_documents(a.docs)
    chunks = chunk_documents(docs, a.max_chars, a.overlap)
    index = Index.build(chunks, a.embedder)
    index.save(a.index_dir)

    shape = index.vectors.shape
    print(f"{len(docs)} doküman → {len(chunks)} parça → vektör matrisi {shape} ({a.embedder})")
    print(f"Index kaydedildi: {a.index_dir}/")


def cmd_chunks(a):
    docs = load_documents(a.docs)
    chunks = chunk_documents(docs, a.max_chars, a.overlap)

    for c in chunks:
        chunk_id = c["id"]
        source = c["source"]
        text = c["text"]
        print(f"--- parça #{chunk_id} | {source} | {len(text)} karakter ---\n{text}\n")

    print(f"Toplam {len(chunks)} parça.")


def _ask(index, question, a):
    hits = index.search(question, k=a.k, mode=a.mode)
    relevant = index.is_relevant(hits)
    use_llm = not a.no_llm
    res = generate.answer(question, hits, relevant, use_llm=use_llm)

    print(f"\nCevap ({res['mode']}): {res['answer']}")
    if res["sources"]:
        print("\nKaynaklar:")
        for line in res["sources"]:
            print("  " + line)


def cmd_ask(a):
    index = Index.load(a.index_dir)
    _ask(index, a.question, a)


def cmd_chat(a):
    index = Index.load(a.index_dir)
    print("Sorunu yaz (çıkmak için boş bırak).")

    while True:
        q = input("\nSoru> ").strip()
        if not q:
            break
        _ask(index, q, a)


def cmd_eval(a):
    index = Index.load(a.index_dir)
    items = load_eval_set(a.eval_set)

    print(f"{len(items)} soru | embedder: {index.embedder.name} | k={a.k}\n")
    hit_label = "hit@" + str(a.k)
    print(f"{'mod':<8} {hit_label:>7} {'MRR':>6}")

    report = evaluate_retrieval(index, items, a.k)
    for mode, r in report.items():
        print(f"{mode:<8} {r['hit@k']:>7.2f} {r['mrr']:>6.2f}")

    failed = report["hybrid"]["failed"] or "yok"
    print("\nHybrid'in kaçırdığı sorular:", failed)

    print("\nBilmiyorum testi (hybrid):")
    abstain_results = evaluate_abstain(index, items, a.k)
    for k, v in abstain_results.items():
        print(f"  {k}: {v}")

    has_llm = generate.llm_available() and not a.no_llm
    if has_llm:
        print("\nUçtan uca (LLM):")
        answer_results = evaluate_answers(index, items, a.k)
        for k, v in answer_results.items():
            print(f"  {k}: {v}")
    else:
        print("\n(LLM anahtarı yok: uçtan uca cevap ölçümü atlandı.)")


def main():
    p = argparse.ArgumentParser(description="Sıfırdan RAG")
    p.add_argument("--docs", default="data/docs")
    p.add_argument("--index-dir", default="index")
    p.add_argument("--embedder", default="tfidf", choices=["tfidf", "st"])
    p.add_argument("--max-chars", type=int, default=400)
    p.add_argument("--overlap", type=int, default=60)
    p.add_argument("--k", type=int, default=3, help="kaç parça getirilsin")
    p.add_argument("--mode", default="hybrid", choices=["vector", "bm25", "hybrid"])
    p.add_argument("--no-llm", action="store_true", help="LLM anahtarı olsa bile kullanma")
    p.add_argument("--eval-set", default="data/eval_set.json")

    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index").set_defaults(fn=cmd_index)
    sub.add_parser("chunks").set_defaults(fn=cmd_chunks)

    sp = sub.add_parser("ask")
    sp.add_argument("question")
    sp.set_defaults(fn=cmd_ask)

    sub.add_parser("chat").set_defaults(fn=cmd_chat)
    sub.add_parser("eval").set_defaults(fn=cmd_eval)

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()