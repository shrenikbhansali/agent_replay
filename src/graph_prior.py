"""Read only requests and their offered menus. Score all ordered pairs before any free-text feedback."""
from graph_public import AREACODES,paths,load,queries,SPLITS,ROOT,sha
from skill_prior import get_reader,score
from lmcore import make_run,meta,now
import numpy as np,torch,sys,argparse
def run(a):
    assert 0<=a.part<a.total
    tick=now();area=AREACODES[a.area]
    files=paths(area)
    d=make_run(f'graph276_{a.model}_{a.area}_{a.part}of{a.total}',a,[__file__,ROOT/'notes/276_workflow_pre.md',
        *[ROOT/'src'/f'{s}.py'for s in ('graph_tasks','graph_public','graph_split','skill_prior','solver_data')]])
    x=load(area);keys=list(x)[a.part::a.total]
    r=get_reader(a.model,276,d)
    shapes=[len(x[k]['menu'])for k in keys]
    items=[t for k in keys for t in queries(area,x[k])]
    assert len(items)==sum(n*n for n in shapes)
    r.check_suffix(items[::369]);diff=r.verify(r.encode(items[:2]))
    print(a.model,area,len(keys),len(items),'start',round(now()-tick,1),flush=True)
    # Sort by rough sizes before exact length bucketing to cut padding and avoid a huge tensor.
    order=np.argsort(list(map(len,items)),kind='stable')
    result=np.empty(len(items),np.float32)
    for b in range(0,len(order),4096):
        ix=order[b:b+4096]
        seq=[items[j] for j in ix]
        batch=a.batch if len(seq[-1])<=1200 else max(16,a.batch//2)
        raw=score(r,seq,batch)
        result[ix]=raw
        print('scored',b+len(ix),round(now()-tick,1),flush=True)
    np.save(d/'scores.npy',result)
    assert r.counts['train']==0
    meta(d/'done.json',dict(keys=keys,shapes=shapes,n=len(items),scores=sha(d/'scores.npy'),readout=diff,wall=now()-tick,
          counts=r.counts,files={p.name:sha(p) for p in files},peak=torch.cuda.max_memory_allocated()/2**20))
    print('complete',a.model,area,len(keys),len(items),round(now()-tick,1),r.counts,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['olmo1','olmo7','olmo13'])
    p.add_argument('area',choices=AREACODES)
    p.add_argument('part',type=int)
    p.add_argument('total',type=int)
    p.add_argument('--batch',type=int,default=64)
    run(p.parse_args())
