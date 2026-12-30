import json
import re

from . import generate
from .index import Index
from .text import turkish_lower

MODES = ("vector", "bm25", "hybrid")


def load_eval_set(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data


def _is_correct(chunk: dict, item: dict) -> bool:
    if chunk["source"] != item["expected_source"]:
        return False

    text = turkish_lower(chunk["text"])
    for kw in item["expected_keywords"]:
        if turkish_lower(kw) in text:
            return True

    return False


def _first_correct_rank(hits, item) -> int | None:
    for rank, h in enumerate(hits, 1):
        if _is_correct(h.chunk, item):
            return rank
    return None


def evaluate_retrieval(index: Index, items: list[dict], k: int = 3) -> dict:
    answerable = []
    for it in items:
        if it["expected_source"]:
            answerable.append(it)

    report = {}

    for mode in MODES:
        ranks = []
        failed = []

        for it in answerable:
            hits = index.search(it["question"], k=k, mode=mode)
            rank = _first_correct_rank(hits, it)
            ranks.append(rank)
            if rank is None:
                failed.append(it["question"])

        hit_count = 0
        mrr_sum = 0.0
        for r in ranks:
            if r is not None:
                hit_count += 1
                mrr_sum += 1 / r

        total = len(ranks)
        report[mode] = {
            "hit@k": hit_count / total,
            "mrr": mrr_sum / total,
            "failed": failed,
        }

    return report


def evaluate_abstain(index: Index, items: list[dict], k: int = 3) -> dict:
    ok_unanswerable = 0
    n_unanswerable = 0
    ok_answerable = 0
    n_answerable = 0

    for it in items:
        hits = index.search(it["question"], k=k)
        relevant = index.is_relevant(hits)

        if not it["expected_source"]:
            n_unanswerable += 1
            if not relevant:
                ok_unanswerable += 1
        else:
            n_answerable += 1
            if relevant:
                ok_answerable += 1

    return {
        "doğru reddetme (dokümanda yok → bilmiyorum)": f"{ok_unanswerable}/{n_unanswerable}",
        "gereksiz reddetme olmadı (cevap var → cevapladı)": f"{ok_answerable}/{n_answerable}",
    }


def evaluate_answers(index: Index, items: list[dict], k: int = 3) -> dict:
    """LLM ile uçtan uca ölçüm."""
    good_fact = 0
    good_cite = 0
    good_abstain = 0
    n_ans = 0
    n_unans = 0

    for it in items:
        hits = index.search(it["question"], k=k)
        relevant = index.is_relevant(hits)
        res = generate.answer(it["question"], hits, relevant, use_llm=True)

        answer_text = res["answer"]
        answer_lower = turkish_lower(answer_text)

        if not it["expected_source"]:
            n_unans += 1
            if "bilmiyorum" in answer_lower:
                good_abstain += 1
            continue

        n_ans += 1

        fact_ok = False
        for kw in it["expected_keywords"]:
            if turkish_lower(kw) in answer_lower:
                fact_ok = True
                break
        if fact_ok:
            good_fact += 1

        cited = set()
        for n in re.findall(r"\[(\d+)\]", answer_text):
            cited.add(int(n))

        cite_ok = False
        for n in cited:
            if 1 <= n <= len(hits):
                hit_source = hits[n - 1].chunk["source"]
                if hit_source == it["expected_source"]:
                    cite_ok = True
                    break
        if cite_ok:
            good_cite += 1

    return {
        "cevap doğru bilgiyi içeriyor": f"{good_fact}/{n_ans}",
        "doğru kaynağı alıntılıyor": f"{good_cite}/{n_ans}",
        "dokümanda olmayana 'bilmiyorum' dedi": f"{good_abstain}/{n_unans}",
    }