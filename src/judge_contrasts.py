"""Conditional question bootstrap on 320 reused development tasks. Shared creation paths are not replicates."""
from collections import defaultdict
from solver_data import OUT,read
from solver_report import csvout
import numpy as np,csv
def run():
    rows=[];allcases=defaultdict(dict)
    for tag in ('v0','big0_all'):
        for r in read(OUT/f'judge257_{tag}_cases.json'):
            vals=np.stack([np.asarray(r[k],float)for k in ('full','either','group')],1)
            assert vals.shape==(320,3)
            data=allcases[r['source'],r['student']]
            key=(r['mode'],r['score'])
            assert key not in data
            data[key]=vals
    rng=np.random.default_rng(257)
    w=rng.multinomial(320,np.ones(320)/320,10000)/320
    for (source,model),bank in allcases.items():
        for kind in ['pilot','vote','oracle']:
            assert all(np.array_equal(x,bank['pilot',kind])for (m,s),x in bank.items()if s==kind)
        for (mode,y),x in bank.items():
            if y not in ['judge4','combo','voteJudge','voteCombo','nearest','memory']:continue
            for ctrl in [('random',y),('pilot',y),('gain',y),('avoid',y),('pilot','pilot'),('pilot','vote'),(mode,'judge0')]:
                if (mode,y)==ctrl or ctrl not in bank:continue
                b=bank[ctrl];lo,hi=np.quantile(w@(x-b),[.025,.975],axis=0)
                for k,metric in enumerate(('five','two','group')):
                    r=dict(solver=source,judge=model,mode=mode,score=y,other=ctrl[0],view=ctrl[1],
                        metric=metric,n=len(x),target=x[:,k].mean(),ref=b[:,k].mean(),delta=(x-b)[:,k].mean(),
                        lo=lo[k],hi=hi[k],won=int(sum(x[:,k]>b[:,k])),lost=int(sum(x[:,k]<b[:,k])))
                    rows.append(r)
                    if mode=='adaptive'and y=='judge4'and metric=='five'and ctrl in [('random','judge4'),('pilot','vote')]:
                        print(source,model,ctrl,*(round(r[z],4)for z in ('target','ref','delta','lo','hi','won','lost')))
    csvout(OUT/'judge257_contrasts.csv',rows)
if __name__=='__main__':run()
