"""Numerical repeatability of the ordinary mixed ALFWorld copy. No game outcomes."""
import sqlite3,os,sys,math
import copy784 as cp
from copy784 import design,prev,fit,ROOT,sha,put,load,config,t,panel
import torch
from safetensors.torch import load_file
OUT=ROOT/'results/program/789'
def dist(p,q):
    x=load_file(str(p));y=load_file(str(q))
    assert set(x)==set(y)and len(x)>0
    old=err=0.;different=nelements=0;high=0.
    for k in sorted(x):
        u=x[k];v=y[k]
        assert u.dtype==v.dtype and u.shape==v.shape
        a=u.to(torch.float64);b=v.to(torch.float64);delta=a-b
        old+=float((a*a).sum());err+=float((delta*delta).sum())
        high=max(high,float(delta.abs().max()))
        different+=int((delta!=0).sum());nelements+=a.numel()
    assert math.isfinite(old)and math.isfinite(err)and old>0
    return dict(l2=math.sqrt(err),max=high,rel=math.sqrt(err/old),n=nelements,diff=different)
def first(y):return next((i for i,v in enumerate(y,1)if v!=0),None)
def run(m,s,j):
    torch.set_num_threads(2)
    b=config(m,s,'B');d,z=cp.origin(b,j)
    paths,history=prev.source(b)
    reference=paths['VX0'].parent
    original=load(reference/'trace.json');new=load(d/'results.json')
    env1,env2=[load(f/'environment.json')for f in [reference,d]]
    for k in ('torch','transformers','peft','python','cuda','model','rank','seed'):
        assert env1[k]==env2[k],k
    tr=panel.FixedSize(t.tokenizer(m))
    out=[]
    for i,row in enumerate(new,1):
        a=original[i];old=paths['VX'+str(i)]
        assert sha(old)==a['weights']==z['bills'][i-1]['original']
        start=paths['VX'+str(i-1)]
        assert row['start']==sha(start)==original[i-1]['weights']
        base,order,fee=fit.prepare(tr,b,i)
        table,steps,budget,info=design.prepare(tr,b,i)
        assert budget==row['budget']
        grad=[];los=[]
        for oldk,newk,x,y in zip(order,steps,a['steps'],row['trace'],strict=True):
            assert oldk==x['keys']and newk==y['keys']
            assert [base[q][1:] for q in oldk]==[table[q][1:]for q in newk]
            assert all(l==1 for q in newk for l in info[q][0])
            for k in ('n','lr','inp','out','padded'):assert x[k]==y[k]
            grad.append(abs(x['grad']-y['grad']));los.append(abs(x['loss']-y['loss']))
        assert len(grad)==32
        p=cp.weight(d,i)
        stats=dist(old,p);unit=dist(start,old)
        item=dict(release=i+1,match=sha(old)==sha(p),**stats,rel_update=stats['l2']/unit['l2'],
                   original_update=unit['l2'],first_grad=first(grad),max_grad=max(grad),max_loss=max(los))
        print(m,s,item,flush=True)
        out.append(item)
    tr.check()
    assert len(out)==5
    dest=OUT/m/(s+'.json')
    dest.parent.mkdir(parents=True,exist_ok=True)
    assert not dest.exists()
    print(put(dest,dict(model=m,order=s,source=reference.name,job=j,check=os.environ['SLURM_JOB_ID'],
              script=sha(cp.Path(__file__)),hardware=[env1['gpu'],env2['gpu']],seal=sha(d/'sealed.json'),rows=out)))
if __name__=='__main__':
    os.umask(0o077)
    for code in sys.argv[1:]:run(*code.split(','))
