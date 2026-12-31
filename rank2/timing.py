"""Measure adaptive evaluation on the same device, including tie and layout checks."""
from pathlib import Path
from collections import defaultdict
import argparse,os,sys,time,json
import numpy as np

from rank2.infer import load_model,inputs,style_score,batches,save,BASE,ROOT,sha,sig
from rank2.exact_grade import GradeQuery,partition
from rank2.encode import CAP

WIDTHS=(128,192,256,320,384,448,512,640,768,896,1024,1280,1536,1792,2048,
        2560,3072,3584,4096,5120,6144,7168,8192)
LIMIT=32768
MODES=('fixed_dense','fixed_serial','fixed_group','dynamic_dense','dynamic_group')

def data(tag,k):
    x,l=inputs(tag,'college_math_pilot')
    with np.load(BASE/'panels/college_math_pilot.npz',allow_pickle=False) as a:
        y=a['y'].copy()
        aliases=a['same'].copy()
    assert np.array_equal(x['ref'],np.take_along_axis(x['ref'],aliases,axis=1))
    assert y.shape==x['ref'].shape and (l<=CAP).all()
    rng=np.random.default_rng(8322600+int(k==64))
    cases=[];all_ids=set()
    for i in range(len(y)):
        v=rng.permutation(y.shape[1])[:k]
        c=y[i,v]
        if c.min()==c.max():continue
        ids=x['ref'][i,v].tolist()
        labels={};count=defaultdict(int)
        for u,g in zip(ids,c):
            assert labels.setdefault(u,int(g))==g
            count[u]+=1
        assert not all_ids.intersection(ids)
        all_ids.update(ids)
        cases.append((list(labels),list(labels.values()),list(count.values())))
    return x,l,cases,len(y)

def shape(length):
    width=WIDTHS[int(np.searchsorted(WIDTHS,length))]
    return width,min(64,LIMIT//width)

def fixed(model,x,ids,w,cap):
    import torch
    a,actual=style_score.pad(x,ids,model.config.pad_token_id)
    arr=np.full((cap,w),model.config.pad_token_id,dtype=np.int64)
    arr[:len(ids),:a.shape[1]]=a
    lengths=np.full(cap,actual[0],dtype=np.int64)
    if len(ids)<cap:arr[len(ids):]=arr[0]
    lengths[:len(ids)]=actual
    device=next(model.parameters()).device
    v=torch.as_tensor(arr,device=device)
    hidden=model.model(input_ids=v,use_cache=False).last_hidden_state
    e=hidden[torch.arange(cap,device=device),torch.as_tensor(lengths-1,device=device)]
    scores=model.score(e).float().cpu().numpy()[:len(ids),0]
    assert np.isfinite(scores).all()
    return scores

def call_plan(ids,l,static):
    a=np.asarray(ids)
    order=a[np.argsort(-l[a],kind='stable')]
    p=0
    while p<len(order):
        length=l[order[p]]
        if static:
            width,cap=shape(length)
            stop=p+1
            while stop<min(p+cap,len(order)) and shape(l[order[stop]])[0]==width:stop+=1
        else:
            width=int(length)
            stop=min(len(order),p+min(64,LIMIT//width));cap=stop-p
        yield order[p:stop].tolist(),width,cap
        p=stop

def evaluate(model,x,l,cases,mode):
    import torch
    torch.cuda.synchronize()
    tic=time.perf_counter()
    static=mode.startswith('fixed_')
    dense=mode.endswith('_dense')
    bundle=mode.endswith('_group')
    stats=dict(mode=mode,rounds=0,tokens=0,padded_tokens=0,physical_slots=0,batches=0)
    seen={}
    def score(ids):
        stats['rounds']+=1
        stats['tokens']+=int(l[ids].sum())
        for items,width,cap in call_plan(ids,l,static):
            if static:out=fixed(model,x,items,width,cap)
            else:out=style_score.score(model,x,items)
            stats['batches']+=1;stats['padded_tokens']+=int(width*cap)
            stats['physical_slots']+=int(cap)
            seen.update(zip(items,out))
    if dense:score([i for ids,_,_ in cases for i in ids])
    else:
        states=[]
        for ids,labels,_ in cases:
            blocks=tuple(partition(labels.count(i),3) for i in range(2)) if bundle else None
            states.append(GradeQuery(labels,blocks=blocks))
        active=list(range(len(states)))
        while active:
            asks=[]
            items=[]
            for r in active:
                request=states[r].next_batch()
                if not request:continue
                packed=[cases[r][0][i] for i in request]
                items.extend(packed)
                asks.append((r,packed))
            if not items:break
            score(items)
            active=[]
            for r,packed in asks:
                states[r].observe([float(seen[i]) for i in packed])
                active.append(r)
    # Retain slot multiplicities in the final grade, including mixed ties.
    numer=[];denom=[]
    for ids,labels,multiplicity in cases:
        best=-np.inf;num=den=0
        for i,g,b in zip(ids,labels,multiplicity):
            if i not in seen:continue
            z=seen[i]
            if z>best:best=z;num=den=0
            if z==best:num+=g*b;den+=b
        numer.append(num);denom.append(den)
    torch.cuda.synchronize()
    stats.update(seconds=time.perf_counter()-tic,unique=len(seen))
    assert min(denom)>0
    if bundle:assert stats['rounds']<=5
    if not dense:
        for st,num,den in zip(states,numer,denom):
            if num==0 or num==den:assert float(st.result().grade)==num/den
            else:assert st.result().calls==len(st.labels)
    return stats,seen,np.divide(numer,denom)

def main(tag,k,reps):
    import torch,transformers
    job=os.environ['SLURM_JOB_ID']
    out=BASE/job
    out.mkdir(exist_ok=False)
    model=load_model(tag)
    x,l,cases,rows=data(tag,k)
    dev=torch.cuda.get_device_name(0)
    # Warm up compute and both scheduling paths. Never reuse a score.
    for branch in ('fixed_group','dynamic_dense'):
        evaluate(model,x,l,cases[:8],branch)
    rng=np.random.default_rng(8346000+k)
    combined=dict(tag=tag,k=k,seed=8322600+int(k==64),order_seed=8346000+k,program=sha(Path(__file__)),
        protocol=sha(ROOT/'prereg/rank2_timing.md'),gpu=dev,job=job,torch=str(torch.__version__),
        transformers=transformers.__version__,mixed=len(cases),n=rows,replicates=[])
    for rep in range(reps):
        order=rng.permutation(MODES).tolist()
        obs={}
        for mode in order:
            obs[mode]=evaluate(model,x,l,cases,mode)
            stats,seen,y=obs[mode]
            ids=np.array(sorted(seen))
            scores=np.array([seen[i] for i in ids])
            np.savez(out/f'{tag}_{k}_{rep}_{mode}.npz',ids=ids,scores=scores,y=y)
            print(rep,mode,'seconds',round(stats['seconds'],3),'rounds',stats['rounds'],'calls',len(ids),flush=True)
        base=obs['fixed_dense'];dynamic=obs['dynamic_dense']
        report=dict(order=order)
        for mode,(info,seen,y) in obs.items():
            for name,(_,ref,target) in [('fixed',base),('dynamic',dynamic)]:
                assert seen.keys()<=ref.keys()
                delta=np.array([float(val)-float(ref[i]) for i,val in seen.items()])
                info[name]=dict(different_logits=int((delta!=0).sum()),abs_mean=float(np.abs(delta).mean()),
                    peak=float(np.abs(delta).max()),different_grades=int((target!=y).sum()),
                    absolute=float(np.abs(target-y).sum()),signed=float((y-target).sum()))
            info['grade_digest']=sig(y);report[mode]=info
            print('compare',mode,info['fixed']['different_logits'],info['fixed']['different_grades'],flush=True)
        combined['replicates'].append(report)
        save(out/f'{tag}_{k}_timing.json',combined)
    print('COMPLETE',job,flush=True)
if __name__=='__main__':
    import torch
    with torch.inference_mode():main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
