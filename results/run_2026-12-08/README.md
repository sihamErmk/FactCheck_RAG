# Full run, 8 December 2026

The whole pipeline, run again on the 200 ASQA questions on a Colab T4 GPU, from commit `5f3831a` (branch `test-ablation-latency`). The slides use this run.

| File | What it holds |
|---|---|
| `colab_run.ipynb` | the notebook with every cell's output: logs, metrics, peak GPU memory, all 200 repairs |
| `baseline.jsonl` | standard RAG answers (notebook step 5) |
| `factcheck_nli.jsonl` | repaired answers, with one snapshot per round (step 8) |
| `eval_nli.json` | standard RAG vs FactCheck-RAG (step 11) |
| `ablation.json` | metrics and latency for T = 0 to 3 rounds (step 13) |
| `manual_check.csv` | 50 claims sampled for checking by hand (step 15), not labeled yet |

| Rounds | Claim P | Cit. recall | Cit. precision | Str-EM | Latency |
|---|---|---|---|---|---|
| 0 (standard RAG) | 0.842 | 0.578 | 0.487 | 0.130 | 7.6 s |
| 1 | 0.941 | 0.605 | 0.511 | 0.125 | 17.2 s |
| 2 | 0.946 | 0.608 | 0.512 | 0.125 | 17.7 s |
| 3 | 0.947 | 0.609 | 0.512 | 0.125 | 17.8 s |

- Peak GPU memory: 11.0 GB reserved (9.8 GB allocated).
- Claim P leaves out answers with no claim. 6 answers lost all their claims during repair; counted as 0, Claim P after repair is 0.917.
- The first full run (the numbers in the main README) gave Claim P 0.857 → 0.945. Its files are not in the repository.

Recompute the ablation from these files, without a GPU:

```bash
python scripts/run_ablation.py --no-citation --factcheck results/run_2026-12-08/factcheck_nli.jsonl --out ablation_check.json
```
