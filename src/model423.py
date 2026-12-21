"""423. Public release only. Generate likelihoods from full and cross-fitted positive archives."""
import os
# Use the same CPU kernel for retrieving all examples in all arms and in replay.
os.environ['OPENBLAS_CORETYPE']='Haswell'
from pair423 import ROOT,OUT,read,write,sha,study,load,contexts,winner,basefiles,inputs,SEEDS
from schoollm import scripts,batches,tokenize,teach,verify,save,stepsizes,pack
import numpy as np
import sys,math
FOLDS=('f0','f1','full')
def files(s):
    return list(dict.fromkeys(scripts(s)+basefiles()+[ROOT/'src'/'model423.py']))
def name(a):return f'pair423_{a.s}_{a.arm}_{a.seed}'
def learnset(a,b,t,tag):
    assert a.arm in 'DM'
    rows=[[u,t.text(u,a.arm),winner(b,u)]for u in t.A]
    n=len(rows);assert len({u for u,x,y in rows})==n
    steps=batches(a.seed*10+FOLDS.index(tag),n,math.ceil(n*a.epochs/a.batch),a.batch)
    for j in range(a.epochs):assert sorted(sum(steps,[])[j*n:(j+1)*n])==list(range(n))
    return rows,steps
def proposals(b,t,key):
    out=[]
    for u in t.V:
        panel=b.ms[u];p=t.text(u,key)
        assert len(panel['pair'])==2
        for i,j in enumerate(panel['pair']):out.append([u+'.'+str(i),p,panel['docs'][j]['sql']])
    return out
def score(r,data):
    import torch
    from lmcore import now
    r.net.eval()
    groups=sorted(data,key=lambda q:len(q[1])+len(q[2]));result={}
    t0=now();padded=0
    with torch.inference_mode():
        for i,records in enumerate(stepsizes(groups,tokens=14336)):
            x,y,ix,j=pack(r.tok,records)
            h=r.decoder(input_ids=x,use_cache=False,return_dict=True).last_hidden_state
            g=r.net.get_base_model().lm_head(h[ix,j])
            ll=-torch.nn.functional.cross_entropy(g.float(),y,reduction='none')
            v=ll.cpu().numpy().astype(np.float64)
            assert np.isfinite(v).all()and max(v)<1.e-6
            offset=0
            for key,p,z in records:
                n=len(z)
                result[key]=[float(v[offset:offset+n].sum()),n,len(p)]
                offset+=n
            assert offset==len(v)
            if i==0:
                # Check the differential reduction against regular shifted language-model loss.
                entire=r.net(input_ids=x[:1],use_cache=False).logits
                a=-torch.nn.functional.cross_entropy(entire[0,j[ix==0]].float(),y[ix==0],reduction='mean')
                gap=abs(float(a)-float(v[:len(records[0][2])].mean()))
                assert gap<.035,(gap,records[0][0])
            padded+=x.numel()
            del h,g,x,y,ll
            if i%55==0:print('rank',len(result),round(now()-t0,1),flush=True)
    assert len(data)==len(result)
    return [result[q[0]]for q in data],dict(padded=padded,tokens=sum(t[1]+t[2]for t in result.values()),
        elapsed=round(now()-t0,3),rows=len(data),gap=gap)
def run(s,arm,seed):
    import torch
    from skill_prior import get_reader
    from lmcore import make_run,now
    a=study(s,arm,seed)
    t0=now();torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_num_threads(3)
    b=load(a.seed)
    d=make_run(name(a),a,files(s));r=get_reader('olmo'+s,a.seed,d,lr=a.peak)
    assert r.net.get_base_model().model is r.decoder
    stages={}
    for tag in FOLDS:
        f=d/tag;f.mkdir()
        t=contexts(b,tag)
        rel=write(f/'ids.json',dict(bank=t.A,test=t.V,demos=t.demos))
        print('fold',s,arm,a.seed,tag,len(t.A),len(t.V),round(now()-t0,1),flush=True)
        r.reset();tr={}
        if arm!='B':
            data,steps=learnset(a,b,t,tag)
            rows=tokenize(r.tok,data)
            before=verify(r,rows)
            trace=teach(r,rows,steps,a.peak)
            after=verify(r,rows)
            tr=dict(train=write(f/'train.json',dict(steps=steps,trace=trace)),
                adapter=save(r,f/'adapter.safetensors'),before=before,after=after,
                inputs=sum(q['input']for q in trace),outputs=sum(q['output']for q in trace))
        scored={}
        for k in 'DMX':
            data=proposals(b,t,k)
            z,info=score(r,tokenize(r.tok,data))
            scored[k]=dict(info=info,hash=write(f/(k+'.json'),z))
            print('context',s,arm,a.seed,tag,k,info,round(now()-t0,1),flush=True)
        peak=round(torch.cuda.max_memory_allocated()/2**20,1)
        stages[tag]=dict(bank=rel,**tr,scores=scored,peak=peak,elapsed=round(now()-t0,2))
        write(f/'done.json',stages[tag])
    doc=dict(public=b.pub,release=b.release,stages=stages,job=os.environ['SLURM_JOB_ID'])
    print('done',s,arm,a.seed,round(now()-t0,1),write(d/'complete.json',doc),flush=True)
if __name__=='__main__':run(*sys.argv[1:])

