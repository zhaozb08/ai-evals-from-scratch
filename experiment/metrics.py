"""Failure detection on the archived test split. Python 3.10+, offline."""
import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def ratio(a, b):
    return a / b if b else None


def metrics(failed, flagged, total):
    tp = len(failed & flagged)
    fp = len(flagged - failed)
    fn = len(failed - flagged)
    tn = total - tp - fp - fn
    return dict(reviews=len(flagged), tp=tp, fp=fp, fn=fn, tn=tn,
                accuracy=ratio(tp + tn, total), precision=ratio(tp, tp + fp),
                recall=ratio(tp, tp + fn), f1=ratio(2*tp, 2*tp + fp + fn),
                f2=ratio(5*tp, 5*tp + fp + 4*fn))


def analyze(rows, budget):
    rows = [r for r in rows if r['split'] == 'test']
    n = len(rows)
    if not n or not 0 <= budget <= n:
        raise ValueError(f'Need test data and a budget between 0 and {n}')
    ids = {int(r['task']) for r in rows}
    if len(ids) != n:
        raise ValueError('Duplicate test task')
    for r in rows:
        if any(r[k] not in ('0', '1') for k in ('benchmark','reply_pass','tuned_pass')):
            raise ValueError('Expected binary labels')
    failed = {int(r['task']) for r in rows if r['benchmark'] == '0'}
    result = dict(total=n, failures=len(failed), budget=budget)
    caught = []
    for name, key in [('reply', 'reply_pass'), ('trace', 'tuned_pass')]:
        flags = {int(r['task']) for r in rows if r[key] == '0'}
        caught.append(flags & failed)
        ranking = sorted((float(r[name + '_score']), int(r['task'])) for r in rows)
        if any(not math.isfinite(s) or not 0 <= s <= 1 for s, _ in ranking):
            raise ValueError('Invalid pass score')
        tied = 0 < budget < n and ranking[budget-1][0] == ranking[budget][0]
        queue = [task for _, task in ranking[:budget]]
        result[name] = dict(original=metrics(failed, flags, n),
                            ranked=metrics(failed, set(queue), n),
                            tie_at_boundary=tied, queue=queue,
                            extra_flags=sorted(flags - set(queue)))
    a, b = caught
    result['overlap'] = dict(both=sorted(a & b), neither=sorted(failed - a - b),
                             reply_only=sorted(a - b), trace_only=sorted(b - a))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budget', type=int, default=27)
    args = parser.parse_args()
    with (ROOT / 'out/measurements.csv').open(encoding='utf-8-sig', newline='') as f:
        report = analyze(csv.DictReader(f), args.budget)
    print(json.dumps(report, indent=2))
