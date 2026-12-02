import copy
import unittest
from research.consistency_audit import agreement_score, analyze, error_auroc, risk_curve
from semantic_shift.data import generate
from semantic_shift.io import fingerprint


class ConsistencyAuditTests(unittest.TestCase):
    def test_invalid_outputs_never_agree(self):
        self.assertEqual(agreement_score(['?', '?', '?']), -1)
        self.assertEqual(agreement_score(['3', '3', '?']), -1)

    def test_numeric_normalization(self):
        self.assertEqual(agreement_score(['1,000', '1000', 'FINAL: 1000']), 1)
        self.assertAlmostEqual(agreement_score(['4', '4', '5']), 2/3)

    def test_ties_are_not_broken_using_labels(self):
        rows=[dict(agreement_score=1,original_correct=True),dict(agreement_score=1,original_correct=False)]
        self.assertEqual(len(risk_curve(rows)),1)
        self.assertEqual(risk_curve(rows)[0]['risk'],.5)
        self.assertEqual(error_auroc(rows),.5)
        self.assertEqual(risk_curve(rows),risk_curve(list(reversed(rows))))

    def test_degenerate_auc(self):
        self.assertIsNone(error_auroc([dict(agreement_score=1,original_correct=False)]))
        rows=[dict(agreement_score=1,original_correct=True),dict(agreement_score=-1,original_correct=False)]
        self.assertEqual(error_auroc(rows),1)

    def setup_run(self):
        rows=[r for r in generate(per_template=1,seed=17) if r['split']=='test']
        preds=[dict(id=r['id'],raw_output=str(r['answer']),output_tokens=1) for r in rows]
        meta=dict(is_demo=False,status='complete',dataset_sha256=fingerprint(rows))
        return rows,preds,meta

    def test_edit_does_not_leak_into_gate(self):
        rows,preds,meta=self.setup_run()
        a,ga=analyze(rows,preds,meta)
        edits={r['id'] for r in rows if r['variant']=='edit'}
        for pred in preds:
            if pred['id'] in edits: pred['raw_output']='garbage'
        b,gb=analyze(rows,preds,meta)
        self.assertEqual(a['accepted'],b['accepted'])
        self.assertEqual([g['agreement_score'] for g in ga],[g['agreement_score'] for g in gb])
        self.assertEqual(b['edit_correct_given_original_correct'],0)
        self.assertIsNone(b['unchanged_edit_rate'])
        self.assertIsNone(b['recorded_tokens']['input_tokens']['equivalent_trio'])

    def test_all_wrong_consensus_is_retained(self):
        rows,preds,meta=self.setup_run()
        for pred in preds: pred['raw_output']='999999'
        s,_=analyze(rows,preds,meta)
        self.assertEqual(s['coverage'],1)
        self.assertEqual(s['selective_accuracy'],0)
        self.assertIsNone(s['correct_answer_retention'])
        self.assertEqual(s['unchanged_edit_rate'],1)

    def test_zero_coverage_is_undefined(self):
        rows,preds,meta=self.setup_run()
        for pred in preds: pred['raw_output']='?'
        s,_=analyze(rows,preds,meta)
        self.assertEqual(s['coverage'],0)
        self.assertIsNone(s['selective_accuracy'])
        self.assertIsNone(s['selective_risk'])

    def test_provenance_and_completeness_rejected(self):
        rows,preds,meta=self.setup_run()
        for bad in (preds[:-1],preds+[preds[0]]):
            with self.assertRaises(ValueError): analyze(rows,bad,meta)
        for change in ({'dataset_sha256':'wrong'},{'is_demo':True},{'status':'partial'}):
            with self.assertRaises(ValueError): analyze(rows,preds,dict(meta,**change))


if __name__=='__main__':
    unittest.main()
