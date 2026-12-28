"""Exploratory grouping of the model notes, independent of judge predictions."""
import csv,json,collections
from pathlib import Path
topics={'I':'Identity or lookup','C':'Changes or cancellations','M':'Money or price','A':'Address','R':'Return or exchange','Q':'Communication or confirmation'}
groups=['RIICCIiIII','MMMQQMIA RR','MMACIMRRRM','CRCAARM M C A','MARQRMMQIR','CRQM M R C C R M','MCQMRRCIIC','QAARRRCRCC','RCMMRMAACR','MCQQMQICAM']
codes=''.join(groups).replace(' ','').upper()
assert len(codes)==100,len(codes)
notes=json.loads(Path('data/notes.json').read_text())
with open('out/open-coding.csv','w',newline='',encoding='utf-8') as f:
 w=csv.writer(f); w.writerow(['task','model observation (unverified)','topic','editorial check'])
 for i,k in enumerate(codes):
    w.writerow([i,notes[str(i)],topics[k],{6:'Four failed user lookups',37:'Tool rejects item, then modification returns order. Benchmark pass. Do not infer payment failure.',41:'Profile changed but no pending-order address writes',32:'Required tracking ID missing from reply; at offset 411 in tool response.'}.get(i,'')])
print(collections.Counter(topics[k] for k in codes))
