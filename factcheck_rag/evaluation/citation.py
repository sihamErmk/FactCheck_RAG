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
import torch
from factcheck_rag import config


def _split_sentences(text: str) -> list[tuple[str, list[int]]]:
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


def _batch_entail(verifier, premises: list[str], hypotheses: list[str]) -> list[float]:
    """Run NLI on (premise, hypothesis) pairs in batches; return entailment probs."""
    if not premises:
        return []
    probs = []
    for i in range(0, len(premises), config.NLI_BATCH):
        bp = premises[i: i + config.NLI_BATCH]
        bh = hypotheses[i: i + config.NLI_BATCH]
        enc = verifier._tok(
            bp, bh,
            truncation="only_first",
            max_length=config.NLI_MAX_LENGTH,
            padding=True,
            return_tensors="pt",
        ).to(verifier.device)
        with torch.no_grad():
            logits = verifier._model(**enc).logits.float()
        probs.extend(torch.softmax(logits, dim=-1)[:, verifier._entail_idx].tolist())
    return probs


def score_answer(answer: str, passages: list, verifier) -> dict:
    sentences = _split_sentences(answer)

    # collect all pairs upfront
    recall_premises, recall_hyps, recall_idx = [], [], []   # idx -> sentence index
    prec_premises, prec_hyps = [], []

    sent_has_cite = []
    sent_cited_passages = []
    for sent, cites in sentences:
        if not sent:
            sent_has_cite.append(False)
            sent_cited_passages.append([])
            continue
        cited = [passages[c - 1] for c in cites if 1 <= c <= len(passages)]
        sent_has_cite.append(bool(cited))
        sent_cited_passages.append(cited)
        if cited:
            # recall: union of cited passages as one premise
            union = " ".join(_passage_text(p) for p in cited)
            recall_premises.append(union)
            recall_hyps.append(sent)
            recall_idx.append(len(sent_has_cite) - 1)
            # precision: each passage individually
            for p in cited:
                prec_premises.append(_passage_text(p))
                prec_hyps.append(sent)

    recall_probs = _batch_entail(verifier, recall_premises, recall_hyps)
    prec_probs   = _batch_entail(verifier, prec_premises,   prec_hyps)

    # reassemble recall scores
    recall_scores = []
    ri = 0
    for has_cite in sent_has_cite:
        if not has_cite:
            recall_scores.append(0.0)
        else:
            recall_scores.append(1.0 if recall_probs[ri] >= verifier.threshold else 0.0)
            ri += 1

    recall   = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
    precision = round(sum(1.0 if p >= verifier.threshold else 0.0 for p in prec_probs) / len(prec_probs), 4) if prec_probs else 0.0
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
