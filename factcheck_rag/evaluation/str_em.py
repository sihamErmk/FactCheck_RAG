"""Str-EM: a question is correct if at least one gold short answer appears
verbatim (case-insensitive) in the generated answer.

ASQA qa_pairs format:
    [{"question": "...", "short_answers": ["ans1", "ans2"]}, ...]

score_answer  -> 1.0 if any short answer found, else 0.0
score_dataset -> mean Str-EM over a list of output rows
"""
import re


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def score_answer(answer: str, qa_pairs: list) -> float:
    """Return 1.0 if every sub-question has at least one short answer in the answer."""
    if not qa_pairs:
        return 0.0
    norm_answer = _normalize(answer)
    for qa in qa_pairs:
        if not any(_normalize(a) in norm_answer for a in qa.get("short_answers", [])):
            return 0.0
    return 1.0


def score_dataset(rows: list) -> float:
    """Mean Str-EM over rows that have qa_pairs."""
    scores = [
        score_answer(r["answer"], r["qa_pairs"])
        for r in rows
        if r.get("qa_pairs")
    ]
    return round(sum(scores) / len(scores), 4) if scores else 0.0
