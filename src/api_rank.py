"""Forecast API relevance from the request and name only. Independent sigmoid scores."""
from api_data import ROOT,fn,read,sha
import argparse,numpy as np,torch
from lmcore import make_run,now,meta
from skill_prior import get_reader,score
def ask(q,k):
    return ('A user may request several operations at once. A plan calls one function for each requested operation. '
            'Would the plan for this request use the proposed function? Answer yes or no.\nRequest: '+q+
            '\nProposed function: '+k+'\nAnswer:')
def run(a):
    start=now()
    p=fn(a.split,'tasks');data=read(p)
    dst=make_run(f'api265rank_{a.split}_{a.model}',a,[__file__,ROOT/'notes/265_calls_pre.md']+
                 [ROOT/'src'/f'{k}.py'for k in ('api_data','skill_nouns','skill_prior')])
    text=[ask(x[field],k)for x in data.values()for field in ('first','q')for k in x['tools']]
    r=get_reader(a.model,265,dst)
    order=np.argsort(list(map(len,text)),kind='stable')
    items=[text[i]for i in order]
    r.check_suffix(text[::101]);diff=r.verify(r.encode(items[:3]))
    raw=score(r,items,a.batch)[np.argsort(order)].reshape(len(data),2,8)
    np.save(dst/'scores.npy',raw)
    assert r.counts['train']==0
    meta(dst/'done.json',dict(rows=len(data),tasks=sha(p),score=sha(dst/'scores.npy'),readout=diff,wall=now()-start,
         counts=r.counts,peak=torch.cuda.max_memory_allocated()/2**20))
    print('done',a.model,a.split,len(data),round(now()-start,2),r.counts)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['olmo1','olmo7','olmo13'])
    p.add_argument('split',choices=['dev','confirm'])
    p.add_argument('--batch',type=int,default=64)
    run(p.parse_args())
