# Consistency is not correctness — saved-output audit

**Exploratory post-hoc analysis, 2026-12-01. No new inference or training.**

Seven real Qwen3-0.6B runs, each with the SAME 60 groups / 240 outputs; 1,680 outputs total. Do not pool these into 420 independent groups. Only three test templates.

Gate: answer the ORIGINAL only when original, paraphrase and reorder all parse and agree. The answer-changing edit and every gold label are excluded from the gate. Gold labels are used only for evaluation. The threshold is a descriptive rule, not tuned or calibrated.

| Run | Original correct | Accepted | Accepted correct | Accepted wrong | Coverage | Selective accuracy | Correct answers retained |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0/60 | 1 | 0 | 1 | 1.7% | 0.0% | N/A |
| B-seed17 | 16/60 | 8 | 2 | 6 | 13.3% | 25.0% | 12.5% |
| B-seed29 | 16/60 | 3 | 0 | 3 | 5.0% | 0.0% | 0.0% |
| C-seed17 | 12/60 | 7 | 1 | 6 | 11.7% | 14.3% | 8.3% |
| C-seed29 | 10/60 | 5 | 0 | 5 | 8.3% | 0.0% | 0.0% |
| E-seed17 | 17/60 | 3 | 2 | 1 | 5.0% | 66.7% | 11.8% |
| E-seed29 | 19/60 | 4 | 1 | 3 | 6.7% | 25.0% | 5.3% |

## What the table means

Selective accuracy applies only to retained originals; it does not measure all-input accuracy, group robustness, or calibrated confidence. Rejecting everything gives undefined accuracy, not 100%. Three agreeing WRONG answers pass the gate. Equal-score groups enter the risk–coverage curve together.

## Counterfactual diagnostic (not used for selection)

| Run | Original-correct groups with a rewrite/reorder failure | Edit correct given original correct | Unchanged prediction / parseable original–edit pairs | Error AUROC |
|---|---:|---:|---:|---:|
| A | 0/0 | N/A | 3/6 | N/A |
| B-seed17 | 14/16 | 68.8% | 21/60 | 0.424 |
| B-seed29 | 16/16 | 62.5% | 4/59 | 0.479 |
| C-seed17 | 11/12 | 25.0% | 26/60 | 0.512 |
| C-seed29 | 10/10 | 20.0% | 17/59 | 0.580 |
| E-seed17 | 15/17 | 5.9% | 24/60 | 0.568 |
| E-seed29 | 18/19 | 63.2% | 17/59 | 0.426 |

AUROC targets incorrect original answers; larger disagreement is the error score. It includes parse failures. An all-wrong run has undefined AUROC. Unchanged-edit rate is descriptive: changing an answer does not establish correctness.

## Cost and scope

The gate needs three model answers per original. Recorded input/output token totals and coverage are in summary.json. Rewriting costs are not measured because these rewrites were pre-authored. No new end-to-end latency was measured. No paid compute was used.

This is not an implementation or reproduction of CCP, LM-Polygraph or Fleet of Agents. There are no token probabilities in the saved outputs, so we cannot compare with entropy, claim-conditioned probability or calibrated abstention. Arithmetic errors are not automatically factual hallucinations.

The original experiment has a format/truncation floor, unmatched data diversity, only two training seeds, three test templates and no independent human semantic review. This audit does not repair those limitations. No generalization, significance or superiority claim is made.

## Reproduce

```bash
python -m research.consistency_audit --output runs/consistency-audit
python -m unittest discover -s tests -v
```

The output directory must not exist. Inputs are checked against the saved dataset fingerprint. Each group is exported, and manifest.json records SHA256 for data, predictions, metadata and this script. Inspect group-records.jsonl to reproduce every numerator. Next: independently reviewed new test templates, a format-sound base-model control, same-input repeated sampling, token-level UQ, and full inference cost.
