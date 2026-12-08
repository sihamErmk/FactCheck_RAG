"""GPU-free tests of the Phase 5 ablation: latency per T from stored snapshots.

    python tests/test_ablation.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from run_ablation import eval_at_t, latency_at


def row(baseline_s, elapsed):
    """A factcheck row whose snapshots finished at the given elapsed_s."""
    return {"baseline_latency_s": baseline_s, "passages": [],
            "qa_pairs": [{"short_answers": ["Paris"]}],
            "snapshots": [{"answer": "Paris.", "claim_precision": 1.0, "elapsed_s": e}
                          for e in elapsed]}


def test_latency_at_each_t():
    r = row(6.0, [5.0, 9.0, 12.0, 14.0])          # check 5 s, then 3 repair rounds
    assert latency_at(r, 0) == 6.0                # T=0 is standard RAG
    assert latency_at(r, 1) == 15.0               # baseline + check + round 1
    assert latency_at(r, 3) == 20.0


def test_early_stop_keeps_last_snapshot_time():
    r = row(6.0, [5.0])                           # nothing to repair: loop stopped at round 0
    assert latency_at(r, 1) == latency_at(r, 3) == 11.0


def test_eval_at_t_reports_mean_latency():
    rows = [row(6.0, [5.0, 9.0]), row(8.0, [4.0])]
    assert eval_at_t(rows, 0, None)["latency_s"] == 7.0
    assert eval_at_t(rows, 2, None)["latency_s"] == 13.5   # (15 + 12) / 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
