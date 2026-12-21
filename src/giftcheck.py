"""Audit the transferred demonstrations, objective and issued workflows independently on CPU."""
from giftfit import files,label,subset,location,get,schedules,digest
from gifts import archive
from structcheck import ROOT,public,truth,sha,read,write,positions,propose,variants,recover,probability
from paircheck import located
import sys,numpy as np,time,torch
def path(c,s,a,t):
    d,=[d for d in (ROOT/'runs').glob(label(c,s,a,t)+'_*') if(d/'complete.json').exists()]
    return d
def run(c,s,a,t):
    torch.set_num_threads(3)
    begin=time.monotonic()
    gift=get(c,a)
    assert gift==archive(c,a)
    d=path(c,s,a,t)
    src=d/'complete.json'
    record=read(src);codes=read(d/'hashes.json')
    assert d.name.endswith('_'+record['job'])and record['gift']==sha(location(c,a))
    for f in files():assert codes[f.name]==sha(f)==sha(d/'code'/f.name)
    b=public(s,a)
    assert b.cert==record['base']and b.z['train']==gift['order']
    keys={u:i for i,u in enumerate(b.z['train'])};cases={}
    for g in gift['examples'].values():assert np.all(truth(b.z,g,'stream')==1)
    if s==c:
        prev=located(c,a,'orig')
        assert read(prev/'verified.json')['src']==sha(prev/'complete.json')
    seen=set();scale=variants()['hit'][1]
    for rule,j,col,plans in schedules(gift):
        key=f'{rule}_{j}_{col}';seen.add(key)
        code=digest(plans);assert record['info'][key]==code
        if code in cases:continue
        stats=record['evals'][code]
        assert key==stats['key'] and stats['hits']==len(plans)
        f=d/(key+'.npz');assert sha(f)==stats['state']
        with np.load(f,allow_pickle=False)as v:p=dict(v.items())
        idx=np.array([keys[u]for u in plans])
        m=p['m'];p['m']=np.zeros((b.n,m.shape[1]),float);p['m'][idx]=m
        # Use the public Gram directly, never the fitting factor or the CUDA tensors.
        X,add,h,pen=recover(b,p,b.n,scale)
        U=subset(b.u,idx)
        A=positions(U,0,len(idx),plans,'cpu')
        value=-probability(A,X+add,h).sum()+pen
        assert abs(value-stats['loss'])<1.e-5 and abs(p['trace'][-1,0]-value)<1.e-5
        q=d/(key+'.json');assert sha(q)==stats['dev']
        goal=read(q);assert goal==propose(b.u,X+add,h,b.n,b.total)
        mismatch=-1
        if s==c and rule=='all':
            row='hit'if col=='P'else'full'
            q0=prev/(row+'_hit_plandev.json')
            assert sha(q0)==read(prev/'complete.json')['cases'][row+'_hit']['dev']
            old=read(q0);mismatch=sum(v!=old[u]for u,v in goal.items())
        cases[code]=dict(value=value,drift=abs(value-stats['loss']),mismatch=mismatch)
        if len(cases)%10==0 or mismatch>=0:print('recovered',len(cases),key,mismatch,round(time.monotonic()-begin,1),flush=True)
    assert seen==set(record['info'])and set(cases)==set(record['evals'])
    done=write(d/'verified.json',dict(code=sha(ROOT/'src'/'giftcheck.py'),src=sha(src),cases=cases))
    print('validated',c,s,a,len(cases),done,round(time.monotonic()-begin,1),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
