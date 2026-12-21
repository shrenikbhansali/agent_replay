"""Generate the frozen, out-of-scene score variants for the native task."""
from lesson_report import runpath,snapshots,policies
from lesson_stream import SEEDS,ROUNDS
from skill_fits_report import getfit
from skill_folds import source,partition
from skill_search import rooms,DST,table,memory,ghash,sha,dumpcsv
from skill_experience import read_traces
from collections import Counter
import numpy as np,sys,json

def build(m):
    folder=DST/'native'
    folder.mkdir(exist_ok=True)
    u=rooms()[512:]
    scores={}; roster=[]
    for seed in SEEDS:
        tr,te=partition(u,seed)
        cnt=Counter()
        for r in te:
            if cnt[r.scene]<5:roster.append(dict(index=r.index,uid=r.uid,seed=seed,scene=r.scene,text=ghash(r.task.initial)))
            cnt[r.scene]+=1
        z,_=getfit(seed,m,False)
        pos,seen=memory(read_traces(source(seed,m)))
        busy=np.log((1+pos.sum(0,keepdims=True))/(1+seen))
        z1={k:z[k]for k in ('base','shuffled','all')}
        z1.update(busy=busy,table=table(pos,seen))
        folder0=runpath(m,seed)
        j,x,c,*_=list(snapshots(folder0,seed,'charge',None,False))[-1]
        assert j==ROUNDS
        z1.update({k:z for k,z in policies(x,c,j).items()if k!='busy'})
        assert len(z1)==8
        scores.update({str(seed)+'_'+k:v for k,v in z1.items()})
    roster=sorted(roster,key=lambda r:r['index'])
    assert len(set(r['index']for r in roster))==len(roster)
    path=folder/f'model_{m}.npz'
    np.savez(path,**scores)
    obj=dict(model=m,score=sha(path),policy=list(z1),cohort=roster)
    (folder/f'cohort_{m}.json').write_text(json.dumps(obj,separators=(',',':')))
    print('locked',m,len(roster),len(set(r['scene']for r in roster)),list(z1),obj['score'])
if __name__=='__main__':build(sys.argv[1])
