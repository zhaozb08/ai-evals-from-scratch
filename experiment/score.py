from pathlib import Path
import json,csv
def read(k):return json.loads(Path('data/'+k+'.json').read_text())
runs=[x for x in read('runs') if x['trial']==0]
A,B=read('reply'),read('trace')
dev,test=range(100,115),range(100)
def tally(scores,threshold,ids):
 out=[0]*4 # correct pass, false pass, false fail, correct fail
 for i in ids:
    out[2*int(scores[str(i)]<threshold)+int(not runs[i]['reward'])]+=1
 return out
def cost(t):
 _,fp,fn,_=tally(B,t,dev)
 return (fp+fn,abs(t-.5),t)
grid=[i/10 for i in range(1,10)]
threshold=min(grid,key=cost)
results={'cutoff':threshold,'dev_grid':{t:tally(B,t,dev) for t in grid}}
for lab,s,t in [('reply',A,.5),('trace',B,.5),('tuned',B,threshold)]:
 results[lab]=tally(s,t,test)
print(results)
results['cases']=[dict(id=i,truth=int(runs[i]['reward']),reply=A[str(i)],trace=B[str(i)]) for i in test]
Path('src/results.json').write_text(json.dumps(results,indent=2))
with open('out/measurements.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['task','split','benchmark','reply_score','trace_score','reply_pass','trace_pass','tuned_pass'])
 for i,x in enumerate(runs):
    a,b=A[str(i)],B[str(i)]
    w.writerow([i,'test' if i<100 else 'development',int(x['reward']),a,b,int(a>=.5),int(b>=.5),int(b>=threshold)])
