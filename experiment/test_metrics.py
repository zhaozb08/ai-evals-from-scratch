"""Run from the repository root with python -m unittest experiment.test_metrics."""
import csv
import unittest
from pathlib import Path
from experiment.metrics import analyze, metrics


class FailureMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / 'out/measurements.csv'
        with path.open(encoding='utf-8-sig', newline='') as f:
            cls.rows = list(csv.DictReader(f))
        cls.result = analyze(cls.rows, 27)

    def test_original(self):
        d = self.result
        self.assertEqual((d['total'], d['failures']), (100, 35))
        a, b = (d[k]['original'] for k in ('reply','trace'))
        self.assertEqual(a, metrics(set(range(35)), set(range(22)) | set(range(35,62)), 100))
        self.assertEqual([b[k] for k in ('tp','fp','fn','tn')], [18,9,17,56])
        self.assertEqual(a['precision'], 22/49)
        self.assertEqual(b['recall'], 18/35)
        self.assertEqual(a['f1'], 44/84)
        self.assertEqual(b['f2'], 90/167)
        self.assertLess(a['f1'], b['f1'])
        self.assertGreater(a['f2'], b['f2'])
        self.assertEqual(d['overlap']['reply_only'], [32,41,42,72,86])
        self.assertEqual(d['overlap']['trace_only'], [33])

    def test_budget(self):
        for k, hits in [('reply',15),('trace',18)]:
            d = self.result[k]
            self.assertFalse(d['tie_at_boundary'])
            self.assertEqual(d['ranked']['reviews'], 27)
            self.assertEqual(d['ranked']['tp'], hits)
        self.assertEqual(len(self.result['reply']['extra_flags']), 22)
        self.assertIsNone(analyze(self.rows, 0)['reply']['ranked']['precision'])
        self.assertEqual(analyze(self.rows, 100)['trace']['ranked']['recall'], 1)
        self.assertIsNone(metrics(set(), set(), 1)['recall'])

    def test_ties_and_validation(self):
        rows = [dict(r, reply_score='0.5') for r in reversed(self.rows)]
        d = analyze(rows, 2)['reply']
        self.assertTrue(d['tie_at_boundary'])
        self.assertEqual(d['queue'], [0, 1])
        for budget in (-1,101):
            with self.assertRaises(ValueError):
                analyze(rows, budget)
        with self.assertRaises(ValueError):
            analyze(rows + rows, 1)
