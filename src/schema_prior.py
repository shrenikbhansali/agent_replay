"""Stage 238. OLMo scores from only public textual requests, table names and fixed templates."""
from schema_public import public,texts
from skill_prior import get_reader,score
from lmcore import ROOT,make_run,sha,meta,now
import torch,numpy as np,argparse,json
def run(a):
    start=now()
    f=public(a.kind)
    dst=make_run(f'schema238_{a.model}_{a.kind}',a,
        [__file__,f,ROOT/'src/schema_load.py',ROOT/'src/schema_public.py',ROOT/'src/skill_prior.py',
         ROOT/'src/skill_nouns.py',ROOT/'notes/238_cycle_pre.md'])
    tasks=json.loads(f.read_text())
    r=get_reader(a.model,238,dst)
    arr=[]
    for db,d in tasks.items():
        n=len(arr)
        arr.extend(texts(d,a.kind))
    # Group by approximate length before batching to limit padding.
    order=np.argsort([len(t)for t in arr],kind='stable')
    r.check_suffix(arr[::35])
    gap=r.verify(r.encode(arr[::len(arr)//3]))
    values=score(r,[arr[i]for i in order],batch=a.batch)[np.argsort(order)]
    offset=0
    results={}
    for db,d in tasks.items():
        n=len(texts(d,a.kind))
        results[db]=values[offset:offset+n].reshape(-1,len(d['tasks']),len(d['actions']))
        offset+=n
    assert offset==len(arr)
    np.savez(dst/'values.npz',**results)
    meta(dst/'complete.json',dict(model=a.model,kind=a.kind,source=sha(f),results=sha(dst/'values.npz'),
         count=r.counts,n=len(values),wall=now()-start,peak=torch.cuda.max_memory_allocated()/2**20,verify=gap))
    print('done',a.model,a.kind,len(values),r.counts,round(now()-start,2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=('olmo1','olmo7','olmo13'))
    p.add_argument('kind',choices=('fields','questions'))
    p.add_argument('--batch',type=int,default=80)
    run(p.parse_args())
