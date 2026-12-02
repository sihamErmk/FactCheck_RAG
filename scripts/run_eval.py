"""Phase 4: evaluate baseline and FactCheck-RAG outputs on ASQA.

Metrics: Str-EM, Citation Recall, Citation Precision, Claim Precision.

    python scripts/run_eval.py --verifier nli
    python scripts/run_eval.py --verifier nli --limit 50

Reads:
    outputs/baseline.jsonl
    outputs/factcheck_<verifier>.jsonl   (or --factcheck path)

Writes:
    outputs/eval_<verifier>.json
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from statistics import mean
from factcheck_rag import config
from factcheck_rag.verification.verifier import build_verifier
from factcheck_rag.evaluation.str_em import score_answer as str_em_answer, score_dataset
from factcheck_rag.evaluation.citation import score_answer as cite_answer, score_dataset as cite_dataset


def load_jsonl(path: str, limit: int = None) -> list:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    return rows[:limit] if limit else rows


def eval_rows(rows: list, verifier, label: str = "") -> dict:
    str_em = score_dataset(rows)

    cite_scores = []
    for i, r in enumerate(rows, 1):
        cite_scores.append(cite_answer(r["answer"], r["passages"], verifier))
        if i % 10 == 0 or i == len(rows):
            print(f"  {label} citation {i}/{len(rows)}", flush=True)
    cit_rec  = round(mean(s["citation_recall"]    for s in cite_scores), 4)
    cit_prec = round(mean(s["citation_precision"] for s in cite_scores), 4)

    cp_vals = [r["claim_precision"] for r in rows if r.get("claim_precision") is not None]
    claim_p = round(mean(cp_vals), 4) if cp_vals else None

    return {
        "n": len(rows),
        "str_em":             str_em,
        "citation_recall":    cit_rec,
        "citation_precision": cit_prec,
        "claim_precision":    claim_p,
    }


def print_table(baseline: dict, factcheck: dict, verifier: str):
    def fmt(v):
        return f"{v:.4f}" if isinstance(v, float) else str(v)

    metrics = ["str_em", "citation_recall", "citation_precision", "claim_precision"]
    col = 22
    print(f"\n{'Metric':<{col}} {'Baseline':>10}  {'FactCheck-RAG':>14}")
    print("-" * (col + 28))
    for m in metrics:
        b, f = baseline.get(m), factcheck.get(m)
        delta = ""
        if isinstance(b, float) and isinstance(f, float):
            delta = f"  ({f - b:+.4f})"
        print(f"{m:<{col}} {fmt(b):>10}  {fmt(f):>14}{delta}")
    print(f"\nVerifier : {verifier}")
    print(f"Questions: baseline={baseline['n']}, factcheck={factcheck['n']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verifier",   choices=["nli", "judge"], default="nli")
    ap.add_argument("--baseline",   default=os.path.join(config.RESULTS_DIR, "baseline.jsonl"))
    ap.add_argument("--factcheck",  default=None)
    ap.add_argument("--out",        default=None)
    ap.add_argument("--limit",      type=int, default=None)
    args = ap.parse_args()

    fc_path = args.factcheck or os.path.join(config.RESULTS_DIR, f"factcheck_{args.verifier}.jsonl")
    out     = args.out       or os.path.join(config.RESULTS_DIR, f"eval_{args.verifier}.json")

    print(f"Loading {args.baseline} ...")
    baseline_rows = load_jsonl(args.baseline, args.limit)
    print(f"Loading {fc_path} ...")
    fc_rows = load_jsonl(fc_path, args.limit)

    # align by sample_id so we compare the same questions
    fc_ids = {r["sample_id"] for r in fc_rows}
    baseline_rows = [r for r in baseline_rows if r["sample_id"] in fc_ids]

    print(f"Loading NLI verifier for citation metrics ...")
    verifier = build_verifier("nli")   # always NLI for citation metrics

    print("Evaluating baseline ...")
    b_scores = eval_rows(baseline_rows, verifier, "baseline")

    print("Evaluating FactCheck-RAG ...")
    f_scores = eval_rows(fc_rows, verifier, "factcheck")

    print_table(b_scores, f_scores, args.verifier)

    result = {"baseline": b_scores, "factcheck": f_scores, "verifier": args.verifier}
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
