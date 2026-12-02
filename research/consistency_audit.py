"""Post-hoc, label-free agreement gate on saved Semantic Shift Lab runs.

Run from repository root: python -m research.consistency_audit
This is not CCP, semantic entropy, calibration, or a new model experiment.
"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from semantic_shift.evaluation import evaluate, parse_answer
from semantic_shift.io import read_jsonl, save_json, write_jsonl

VARIANTS = ('original', 'paraphrase', 'reorder', 'edit')
RUNS = ('A', 'B-seed17', 'B-seed29', 'C-seed17', 'C-seed29', 'E-seed17', 'E-seed29')


def ratio(a, b):
    return a / b if b else None


def agreement_score(outputs):
    """Only three equivalent-input predictions enter the gate; no gold/edit.

    An invalid parse rejects the entire group. Missing != agreeing missing.
    Scores are ordinal, not probabilities of correctness.
    """
    if len(outputs) != 3:
        raise ValueError('Exactly three equivalent-input outputs required')
    values = [parse_answer(x) for x in outputs]
    if any(v is None for v in values):
        return -1.0
    return sum(v == values[0] for v in values) / 3


def error_auroc(records):
    wrong = [-r['agreement_score'] for r in records if not r['original_correct']]
    right = [-r['agreement_score'] for r in records if r['original_correct']]
    if not wrong or not right:
        return None
    return sum((w > c) + .5 * (w == c) for w in wrong for c in right) / (len(wrong) * len(right))


def risk_curve(records):
    """Include entire score ties: never order tied examples using labels/IDs."""
    curve = []
    for threshold in sorted({r['agreement_score'] for r in records}, reverse=True):
        accepted = [r for r in records if r['agreement_score'] >= threshold]
        errors = sum(not r['original_correct'] for r in accepted)
        curve.append(dict(threshold=threshold, n=len(accepted), errors=errors,
                          coverage=len(accepted)/len(records), risk=errors/len(accepted)))
    return curve


def summarize(records):
    n = len(records)
    if not n:
        raise ValueError('Empty group set')
    accepted = [r for r in records if r['agreement_score'] == 1]
    orig_correct = [r for r in records if r['original_correct']]
    valid_edit = [r for r in records if r['edit_pair_parseable']]
    a_correct = sum(r['original_correct'] for r in accepted)
    return dict(n_groups=n, original_correct=len(orig_correct), original_accuracy=len(orig_correct)/n,
                accepted=len(accepted), accepted_correct=a_correct,
                accepted_wrong=len(accepted)-a_correct, coverage=len(accepted)/n,
                selective_accuracy=ratio(a_correct, len(accepted)),
                selective_risk=ratio(len(accepted)-a_correct, len(accepted)),
                correct_answer_retention=ratio(a_correct, len(orig_correct)),
                group_all_correct=sum(r['all_correct'] for r in records),
                rewrite_failures_given_original_correct=sum(not r['invariant_correct'] for r in orig_correct),
                rewrite_failure_rate_given_original_correct=ratio(sum(not r['invariant_correct'] for r in orig_correct),len(orig_correct)),
                edit_correct_given_original_correct=ratio(sum(r['edit_correct'] for r in orig_correct),len(orig_correct)),
                parseable_edit_pairs=len(valid_edit),
                unchanged_after_answer_changing_edit=sum(r['unchanged_edit'] for r in valid_edit),
                unchanged_edit_rate=ratio(sum(r['unchanged_edit'] for r in valid_edit),len(valid_edit)),
                error_detection_auroc=error_auroc(records), risk_coverage=risk_curve(records))


def analyze(rows, predictions, meta):
    # Existing validation verifies fingerprint, exact IDs, data structure and usage.
    evaluate(rows, predictions, meta, repeats=1)
    if meta.get('status') != 'complete' or meta['is_demo']:
        raise ValueError('Only complete real-model runs are accepted')
    if any(r['split'] != 'test' for r in rows):
        raise ValueError('This post-hoc audit expects the fixed test split')
    lookup = {p['id']: p for p in predictions}
    groups = defaultdict(dict)
    for row in rows:
        groups[row['group_id']][row['variant']] = row
    records = []
    for gid, group in sorted(groups.items()):
        rs = [group[v] for v in VARIANTS]
        ps = [lookup[r['id']] for r in rs]
        outputs = [p['raw_output'] for p in ps]
        values = [parse_answer(x) for x in outputs]
        correct = [v is not None and v == r['answer'] for v, r in zip(values, rs)]
        valid_pair = values[0] is not None and values[3] is not None
        records.append(dict(group_id=gid, template_id=rs[0]['template_id'],
                            agreement_score=agreement_score(outputs[:3]),
                            original_correct=correct[0], invariant_correct=all(correct[:3]),
                            edit_correct=correct[3], all_correct=all(correct),
                            edit_pair_parseable=valid_pair,
                            unchanged_edit=valid_pair and values[0] == values[3],
                            prompts=[r['prompt'] for r in rs], gold=[r['answer'] for r in rs],
                            parsed=values, raw_outputs=outputs))
    result = summarize(records)
    result['by_template'] = {t:summarize([r for r in records if r['template_id']==t])
                             for t in sorted({r['template_id'] for r in records})}
    # Actual recorded tokens only; each equivalent input is a separate call.
    # Shared batch timings are NOT summed per record.
    original_ids = {r['id'] for r in rows if r['variant']=='original'}
    equivalent_ids = {r['id'] for r in rows if r['variant']!='edit'}
    result['recorded_tokens'] = {}
    for field in ('input_tokens', 'output_tokens'):
        counts = [p.get(field) for p in predictions if p['id'] in equivalent_ids]
        complete = all(type(c) is int and c >= 0 for c in counts)
        one = sum(p[field] for p in predictions if p['id'] in original_ids) if complete else None
        three = sum(counts) if complete else None
        result['recorded_tokens'][field] = dict(original=one,equivalent_trio=three,
            ratio=ratio(three,one) if complete else None,coverage=sum(type(c) is int and c>=0 for c in counts)/len(counts))
    return result, records


def pct(v):
    return 'N/A' if v is None else f'{100*v:.1f}%'


def report(results):
    lines = ['# Consistency is not correctness — saved-output audit', '',
        '**Exploratory post-hoc analysis, 2026-12-01. No new inference or training.**', '',
        'Seven real Qwen3-0.6B runs, each with the SAME 60 groups / 240 outputs; 1,680 outputs total. '
        'Do not pool these into 420 independent groups. Only three test templates.', '',
        'Gate: answer the ORIGINAL only when original, paraphrase and reorder all parse and agree. '
        'The answer-changing edit and every gold label are excluded from the gate. '
        'Gold labels are used only for evaluation. The threshold is a descriptive rule, not tuned or calibrated.', '',
        '| Run | Original correct | Accepted | Accepted correct | Accepted wrong | Coverage | Selective accuracy | Correct answers retained |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, s in results.items():
        lines.append(f"| {name} | {s['original_correct']}/60 | {s['accepted']} | {s['accepted_correct']} | {s['accepted_wrong']} | {pct(s['coverage'])} | {pct(s['selective_accuracy'])} | {pct(s['correct_answer_retention'])} |")
    lines += ['', '## What the table means', '',
        'Selective accuracy applies only to retained originals; it does not measure all-input accuracy, '
        'group robustness, or calibrated confidence. Rejecting everything gives undefined accuracy, not 100%. '
        'Three agreeing WRONG answers pass the gate. Equal-score groups enter the risk–coverage curve together.', '',
        '## Counterfactual diagnostic (not used for selection)', '',
        '| Run | Original-correct groups with a rewrite/reorder failure | Edit correct given original correct | Unchanged prediction / parseable original–edit pairs | Error AUROC |',
        '|---|---:|---:|---:|---:|']
    for name,s in results.items():
        auroc='N/A' if s['error_detection_auroc'] is None else f"{s['error_detection_auroc']:.3f}"
        lines.append(f"| {name} | {s['rewrite_failures_given_original_correct']}/{s['original_correct']} | {pct(s['edit_correct_given_original_correct'])} | {s['unchanged_after_answer_changing_edit']}/{s['parseable_edit_pairs']} | {auroc} |")
    lines += ['', 'AUROC targets incorrect original answers; larger disagreement is the error score. '
        'It includes parse failures. An all-wrong run has undefined AUROC. '
        'Unchanged-edit rate is descriptive: changing an answer does not establish correctness.', '',
        '## Cost and scope', '',
        'The gate needs three model answers per original. Recorded input/output token totals and coverage '
        'are in summary.json. Rewriting costs are not measured because these rewrites were pre-authored. '
        'No new end-to-end latency was measured. No paid compute was used.', '',
        'This is not an implementation or reproduction of CCP, LM-Polygraph or Fleet of Agents. '
        'There are no token probabilities in the saved outputs, so we cannot compare with entropy, '
        'claim-conditioned probability or calibrated abstention. Arithmetic errors are not automatically factual hallucinations.', '',
        'The original experiment has a format/truncation floor, unmatched data diversity, only two training '
        'seeds, three test templates and no independent human semantic review. This audit does not repair '
        'those limitations. No generalization, significance or superiority claim is made.', '',
        '## Reproduce', '', '```bash', 'python -m research.consistency_audit --output runs/consistency-audit',
        'python -m unittest discover -s tests -v', '```', '',
        'The output directory must not exist. Inputs are checked against the saved dataset fingerprint. '
        'Each group is exported, and manifest.json records SHA256 for data, predictions, metadata and this script. '
        'Inspect group-records.jsonl to reproduce every numerator. Next: independently reviewed new test templates, '
        'a format-sound base-model control, same-input repeated sampling, token-level UQ, and full inference cost.', '']
    return '\n'.join(lines)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',type=Path,default=Path('research/local-pilot-fp32'))
    p.add_argument('--output',type=Path,default=Path('research/neurips2026-consistency-audit'))
    args=p.parse_args()
    if args.output.exists():
        p.error('Output already exists; choose a fresh directory')
    data=args.pilot/'data.jsonl'
    rows=[r for r in read_jsonl(data) if r['split']=='test']
    results={}; records=[]; files=[data,Path(__file__)]
    for name in RUNS:
        pred=args.pilot/name/'predictions.jsonl'; meta=args.pilot/name/'metadata.json'
        result, groups=analyze(rows,read_jsonl(pred),json.loads(meta.read_text()))
        results[name]=result
        records.extend(dict(run=name,**r) for r in groups)
        files.extend([pred,meta])
    args.output.mkdir(parents=True)
    save_json(args.output/'summary.json',results)
    write_jsonl(args.output/'group-records.jsonl',records)
    # Paths are portable repository-relative paths, never personal host paths.
    root=Path(__file__).resolve().parents[1]
    manifest={str(f.resolve().relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    save_json(args.output/'manifest.json',manifest)
    (args.output/'REPORT.md').write_text(report(results),encoding='utf-8')
    print(report(results))


if __name__=='__main__':
    main()
