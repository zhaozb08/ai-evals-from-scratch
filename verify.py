"""Check the archived episode results after running the analysis scripts."""
import csv
import json
from pathlib import Path

results = json.loads(Path('src/results.json').read_text())
assert results['cutoff'] == 0.7
assert results['reply'] == [38, 13, 27, 22]
assert results['trace'] == results['tuned'] == [56, 17, 9, 18]
with open('out/measurements.csv', newline='') as f:
    rows = list(csv.DictReader(f))
test = [r for r in rows if r['split'] == 'test']
assert len(rows) == 115 and len(test) == 100
for col, expected in [('reply_pass', 60), ('tuned_pass', 74)]:
    assert sum(r[col] == r['benchmark'] for r in test) == expected
with open('out/open-coding.csv', encoding='utf-8', newline='') as f:
    assert len(list(csv.DictReader(f))) == 100
print('Verified 100 test cases, 15 development cases and the published scores.')
