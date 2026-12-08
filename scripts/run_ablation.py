"""Phase 5: T-round ablation — compare T=0 (baseline) vs T=1, T=2, T=3.

Claim Precision at each T is read directly from the per-round snapshots
already stored in factcheck_nli.jsonl (no GPU needed for that column).
Citation Recall, Citation Precision and Str-EM at T=1/2 are computed from
the snapshot answer texts, so the NLI verifier is loaded once.
Latency at each T is read from the per-round elapsed_s, so it is measured,
not estimated: T=0 is standard RAG, T>=1 adds the check and repair rounds.

    python scripts/run_ablation.py                  # uses outputs/factcheck_nli.jsonl
    python scripts/run_ablation.py --limit 20       # first 20 questions only
    python scripts/run_ablation.py --no-citation    # skip citation metrics (no GPU)

Writes outputs/ablation.json
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from statistics import mean
from factcheck_rag import config
from factcheck_rag.evaluation.str_em import score_answer as str_em_answer


def load_jsonl(path, limit=None):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    return rows[:limit] if limit else rows


def snapshot_at(row, t):
    """Return the snapshot closest to round t (last snapshot if t > n_rounds)."""
    snaps = row["snapshots"]
    return snaps[min(t, len(snaps) - 1)]


def latency_at(row, t):
    """Seconds per question when the loop is capped at T=t rounds."""
    if t == 0:
        return row["baseline_latency_s"]          # standard RAG: no check, no repair
    # elapsed_s counts from the start of the repair, so it includes the round-0 check
    return row["baseline_latency_s"] + snapshot_at(row, t)["elapsed_s"]


def eval_at_t(rows, t, verifier, baseline_rows=None):
    """Compute all metrics for a given T using snapshot answer texts."""
    # build synthetic rows with the answer at round t
    synth = []
    for row in rows:
        snap = snapshot_at(row, t)
        synth.append({
            "answer":   snap["answer"],
            "passages": row["passages"],
            "qa_pairs": row.get("qa_pairs"),
            "claim_precision": snap["claim_precision"],
        })

    str_em = round(mean(
        str_em_answer(r["answer"], r["qa_pairs"])
        for r in synth if r.get("qa_pairs")
    ), 4)

    cp_vals = [r["claim_precision"] for r in synth if r["claim_precision"] is not None]
    claim_p = round(mean(cp_vals), 4) if cp_vals else None
    latency = round(mean(latency_at(row, t) for row in rows), 2)

    if verifier is None:
        return {"str_em": str_em, "claim_precision": claim_p, "latency_s": latency,
                "citation_recall": None, "citation_precision": None}

    from factcheck_rag.evaluation.citation import score_answer as cite_answer  # needs torch

    cite_scores = []
    for i, r in enumerate(synth, 1):
        cite_scores.append(cite_answer(r["answer"], r["passages"], verifier))
        if i % 10 == 0 or i == len(synth):
            print(f"  T={t} citation {i}/{len(synth)}", flush=True)

    return {
        "str_em":             str_em,
        "claim_precision":    claim_p,
        "latency_s":          latency,
        "citation_recall":    round(mean(s["citation_recall"]    for s in cite_scores), 4),
        "citation_precision": round(mean(s["citation_precision"] for s in cite_scores), 4),
    }


def print_table(results, max_rounds):
    metrics = ["claim_precision", "citation_recall", "citation_precision", "str_em", "latency_s"]
    col = 22
    header = f"{'T':<4}" + "".join(f"{m:>20}" for m in metrics)
    print("\n" + header)
    print("-" * len(header))
    for t in range(0, max_rounds + 1):
        label = f"T={t}" + (" (baseline)" if t == 0 else "")
        r = results[t]
        row = f"{label:<4}" + "".join(
            f"{r[m]:>20.4f}" if isinstance(r[m], float) else f"{'n/a':>20}"
            for m in metrics
        )
        print(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--factcheck", default=os.path.join(config.RESULTS_DIR, "factcheck_nli.jsonl"))
    ap.add_argument("--out",       default=os.path.join(config.RESULTS_DIR, "ablation.json"))
    ap.add_argument("--limit",     type=int, default=None)
    ap.add_argument("--no-citation", action="store_true", help="skip citation metrics (no GPU needed)")
    args = ap.parse_args()

    print(f"Loading {args.factcheck} ...")
    rows = load_jsonl(args.factcheck, args.limit)
    max_rounds = max(len(r["snapshots"]) - 1 for r in rows)
    print(f"{len(rows)} questions, max rounds stored = {max_rounds}")

    verifier = None
    if not args.no_citation:
        from factcheck_rag.verification.verifier import build_verifier
        print("Loading NLI verifier ...")
        verifier = build_verifier("nli")

    results = {}
    for t in range(0, max_rounds + 1):
        print(f"Evaluating T={t} ...")
        results[t] = eval_at_t(rows, t, verifier)

    print_table(results, max_rounds)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"n": len(rows), "max_rounds": max_rounds,
                   "results": {str(t): v for t, v in results.items()}}, f, indent=2)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
