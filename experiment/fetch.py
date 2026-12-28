from pathlib import Path
from urllib.request import urlretrieve
import json
root=Path(__file__).resolve().parents[1]
rev='59a200c6d575d595120f1cb70fea53cef0632f6b'
for name,path in [('runs.json','historical_trajectories/gpt-4o-retail.json'),('LICENSE.txt','LICENSE')]:
 dest=root/'data'/name
 if not dest.exists():urlretrieve(f'https://raw.githubusercontent.com/sierra-research/tau-bench/{rev}/{path}',dest)
d=json.loads((root/'data/runs.json').read_text())
print(len(d),d[0].keys(),str(d[0])[:500],str(d[0])[-400:])
