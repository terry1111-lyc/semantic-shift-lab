# Consistency is not correctness

**An exploratory, zero-new-inference audit of a small language model.**

[Full audit](research/neurips2026-consistency-audit/REPORT.md) · [Machine-readable results](research/neurips2026-consistency-audit/summary.json) · [All group records](research/neurips2026-consistency-audit/group-records.jsonl) · [Source](research/consistency_audit.py) · [Original study](research/local-pilot-fp32/REPORT.zh-CN.md)

## Research question

Can agreement across meaning-preserving input transformations identify correct answers, while remaining sensitive to answer-changing edits?

We re-analyze 1,680 saved outputs from seven Qwen3-0.6B runs. Each run uses the same 60 test groups with an original, paraphrase, fact reordering and answer-changing edit. An answer is retained only if the three equivalent-input responses parse and agree. The gate never sees gold answers or the answer-changing edit. This is a post-hoc diagnostic, not a calibrated abstention method or a new training experiment.

| Run | Retained / 60 | Correct among retained | Incorrect among retained |
|---|---:|---:|---:|
| A | 1 | 0 | 1 |
| B-seed17 | 8 | 2 | 6 |
| B-seed29 | 3 | 0 | 3 |
| C-seed17 | 7 | 1 | 6 |
| C-seed29 | 5 | 0 | 5 |
| E-seed17 | 3 | 2 | 1 |
| E-seed29 | 4 | 1 | 3 |

Agreement admitted incorrect answers in every run. For example, B-seed17 retained 8/60 groups; 6 of those 8 original answers were incorrect. E-seed17 retained only three groups, so its 2/3 retained accuracy must not be read as a broadly reliable result. All runs and seeds are reported, not just that favorable fraction.

![Retained correct and incorrect answers](research/neurips2026-consistency-audit/retained-answers.png)

## Reproduce without a GPU or API

From the repository root, with Python 3.10+:

```bash
python -m research.consistency_audit --output runs/consistency-audit
python -m unittest discover -s tests -v
```

The audit uses only the Python standard library and this repository's evaluation code. It refuses existing output directories, missing/duplicate predictions, mismatched dataset fingerprints, partial runs and demonstration fixtures. The checked-in manifest pins inputs and the analysis source with SHA256. Reproduction performs no model downloads or inference. To redraw the optional figure, install matplotlib separately and run `python -m research.plot_consistency_audit`.

Validation: 39 tests passed and one optional real-library integration test was skipped in this extension's local check. The eight added tests cover wrong-answer agreement, invalid parses, tied confidence scores, undefined metrics, exclusion of edits from selection and provenance failures. Prior model experiments are preserved; their integration tests were not rerun here.

## Interpretation and next experiment

- The signal is agreement across different equivalent inputs. It is not semantic entropy or same-prompt self-consistency sampling, and is not a probability of correctness.
- Three model answers are needed per original. Rewriting costs are excluded because prompts were pre-authored. No new latency measurement is claimed.
- Gold arithmetic programs support offline scoring only; they are not passed to the gate. An oracle using them is not a deployable natural-language verifier.
- There are only three test templates, two training seeds, a severe baseline format/truncation floor and unmatched training-data diversity. The 60 groups are reused across runs. No superiority, statistical significance or generalization is established.
- Next experiment: fix decoding on a separate development set; independently review new templates; compare repeated same-input sampling with equivalent-input disagreement at equal token budgets; add token-level UQ; measure risk–coverage and fact-edit correctness separately. Freeze the protocol before collecting new test outputs.

## Research connections

- [LM-Polygraph benchmark, TACL 2025](https://aclanthology.org/2025.tacl-1.11/): controlled evaluation of uncertainty signals. Our audit adds a small behavioral diagnostic, not a reimplementation.
- [Claim Conditioned Probability, Findings of ACL 2024](https://aclanthology.org/2024.findings-acl.558/): separates claim-value uncertainty from other generation uncertainty. Our saved outputs lack the probabilities needed to run CCP.
- [Fleet of Agents, ICML 2025](https://proceedings.mlr.press/v267/klein25a.html): search quality versus cost. Our audit raises an analogous question about the utility of paying for extra answers; it does not reproduce FoA.
- [LLM-Modulo, ICML 2024 position paper](https://proceedings.mlr.press/v235/kambhampati24a.html): motivates distinguishing agreement from external verification.

## 中文口头介绍

我研究小语言模型什么时候应该保持答案、什么时候应该因事实变化而改变答案。已有六次 LoRA 训练和七组评估；这次对保存的真实输出补做了分析：只有原题、等价改写、事实重排三次答案一致才保留原答案。在 B-seed17 中保留了 8/60 组，其中 6 组原答案仍错误。这不是新方法优越性的证据，而是一个可复现的失败诊断。我下一步希望比较：同输入采样、等价输入扰动和 token-level uncertainty，在同等成本下谁更能预测错误。
