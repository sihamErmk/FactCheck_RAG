"""Phase 5: sample 50 claims for manual validation.

Reads outputs/factcheck_nli.jsonl, samples claims across three strata:
  - supported by NLI (random sample)
  - unsupported by NLI (all, up to the quota)
  - NLI/judge disagreements from outputs/verified_judge.jsonl (if available)

Writes outputs/manual_check.csv with columns:
  id, question, claim, evidence, nli_verdict, nli_score,
  judge_verdict, human_verdict, notes

human_verdict and notes are left blank for hand-labeling.

    python scripts/run_manual_check.py              # 50 claims
    python scripts/run_manual_check.py --n 30       # smaller sample
"""
import argparse, csv, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from factcheck_rag import config
from factcheck_rag.verification.verifier import _passage_text


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def evidence_text(claim, passages):
    cites = [c for c in claim.get("citations", []) if 1 <= c <= len(passages)]
    srcs = [passages[c - 1] for c in cites] if cites else passages[:3]
    return " | ".join(_passage_text(p)[:300] for p in srcs)


def collect_claims(fc_rows, judge_index):
    """Return (supported_pool, unsupported_pool, disagreement_pool)."""
    supported, unsupported, disagreements = [], [], []

    for row in fc_rows:
        q = row["question"]
        passages = row["passages"]
        for c in row.get("claims", []):
            entry = {
                "question":     q,
                "claim":        c["text"],
                "evidence":     evidence_text(c, passages),
                "nli_verdict":  "SUPPORTED" if c["supported"] else "UNSUPPORTED",
                "nli_score":    c.get("score", ""),
                "judge_verdict": "",
            }
            # look up judge verdict if available
            jkey = (q, c["text"])
            if jkey in judge_index:
                entry["judge_verdict"] = judge_index[jkey]
                if entry["judge_verdict"] != entry["nli_verdict"]:
                    disagreements.append(entry)
                    continue
            if c["supported"]:
                supported.append(entry)
            else:
                unsupported.append(entry)

    return supported, unsupported, disagreements


def build_judge_index(judge_path):
    """Map (question, claim_text) -> judge verdict string."""
    if not os.path.exists(judge_path):
        return {}
    index = {}
    for row in load_jsonl(judge_path):
        q = row["question"]
        for c in row.get("check", {}).get("claims", []):
            verdict = "SUPPORTED" if c["supported"] else "UNSUPPORTED"
            index[(q, c["text"])] = verdict
    return index


def sample(pool, n, rng):
    return rng.sample(pool, min(n, len(pool)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--factcheck", default=os.path.join(config.RESULTS_DIR, "factcheck_nli.jsonl"))
    ap.add_argument("--judge",     default=os.path.join(config.RESULTS_DIR, "verified_judge.jsonl"))
    ap.add_argument("--out",       default=os.path.join(config.RESULTS_DIR, "manual_check.csv"))
    ap.add_argument("--n",         type=int, default=50)
    ap.add_argument("--seed",      type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)

    print(f"Loading {args.factcheck} ...")
    fc_rows = load_jsonl(args.factcheck)

    judge_index = build_judge_index(args.judge)
    if judge_index:
        print(f"Loaded judge verdicts from {args.judge} ({len(judge_index)} claims)")
    else:
        print("No judge file found — judge_verdict column will be empty")

    supported, unsupported, disagreements = collect_claims(fc_rows, judge_index)
    print(f"Claim pools — supported: {len(supported)}, unsupported: {len(unsupported)}, "
          f"disagreements: {len(disagreements)}")

    # strata: ~40% disagreements/unsupported, rest supported
    n_dis  = min(len(disagreements), args.n // 5)
    n_uns  = min(len(unsupported),   args.n // 5)
    n_sup  = args.n - n_dis - n_uns

    chosen = (
        sample(disagreements, n_dis, rng) +
        sample(unsupported,   n_uns, rng) +
        sample(supported,     n_sup, rng)
    )
    rng.shuffle(chosen)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fields = ["id", "question", "claim", "evidence",
              "nli_verdict", "nli_score", "judge_verdict",
              "human_verdict", "notes"]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i, row in enumerate(chosen, 1):
            w.writerow({
                "id":            i,
                "question":      row["question"],
                "claim":         row["claim"],
                "evidence":      row["evidence"],
                "nli_verdict":   row["nli_verdict"],
                "nli_score":     row["nli_score"],
                "judge_verdict": row["judge_verdict"],
                "human_verdict": "",
                "notes":         "",
            })

    print(f"Saved {len(chosen)} claims to {args.out}")
    print(f"  disagreements: {n_dis}, unsupported: {n_uns}, supported: {n_sup}")
    print("Open the CSV, fill in human_verdict (SUPPORTED / UNSUPPORTED) and notes.")


if __name__ == "__main__":
    main()
