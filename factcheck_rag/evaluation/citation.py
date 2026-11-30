"""ALCE citation metrics: citation recall and citation precision.

Both metrics operate at the sentence level using NLI (DeBERTa-v3).

Definitions (ALCE paper):
  Citation Recall    : fraction of sentences supported by their cited passages
  Citation Precision : fraction of (sentence, cited-passage) pairs where the
                       passage actually supports the sentence

A sentence with no citations contributes 0 to both metrics.

Public API
----------
score_answer(answer, passages, verifier) -> {"citation_recall": float, "citation_precision": float}
score_dataset(rows, verifier)            -> {"citation_recall": float, "citation_precision": float}
"""
import re


# ------------------------------------------------------------------ helpers
def _split_sentences(text: str) -> list[tuple[str, list[int]]]:
    """Return [(sentence_text, [citation_numbers])].
    Citations are [n] tags at the end of a sentence.
    """
    results = []
    for sent in re.split(r"(?<=[.!?])\s+", text.strip()):
        sent = sent.strip()
        if not sent:
            continue
        cites = [int(m) for m in re.findall(r"\[(\d+)\]", sent)]
        clean = re.sub(r"\[\d+\]", "", sent).strip()
        results.append((clean, cites))
    return results


def _passage_text(p: dict) -> str:
    title = p.get("title", "")
    return f"{title}. {p['text']}" if title else p["text"]


# ------------------------------------------------------------------ scoring
def score_answer(answer: str, passages: list, verifier) -> dict:
    sentences = _split_sentences(answer)

    recall_scores = []
    precision_pairs = []   # (sentence, passage) pairs to verify

    for sent, cites in sentences:
        if not sent:
            continue
        cited_passages = [passages[c - 1] for c in cites if 1 <= c <= len(passages)]
        if not cited_passages:
            recall_scores.append(0.0)
            continue

        # recall: is the sentence supported by the union of its cited passages?
        res = verifier.verify(sent, cited_passages)
        recall_scores.append(1.0 if res["supported"] else 0.0)

        # precision: each individual cited passage
        for p in cited_passages:
            res_p = verifier.verify(sent, [p])
            precision_pairs.append(1.0 if res_p["supported"] else 0.0)

    recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
    precision = round(sum(precision_pairs) / len(precision_pairs), 4) if precision_pairs else 0.0
    return {"citation_recall": recall, "citation_precision": precision}


def score_dataset(rows: list, verifier) -> dict:
    all_recall, all_prec = [], []
    for r in rows:
        s = score_answer(r["answer"], r["passages"], verifier)
        all_recall.append(s["citation_recall"])
        all_prec.append(s["citation_precision"])
    return {
        "citation_recall":    round(sum(all_recall) / len(all_recall), 4) if all_recall else 0.0,
        "citation_precision": round(sum(all_prec)   / len(all_prec),   4) if all_prec   else 0.0,
    }
