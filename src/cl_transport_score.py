"""Separate privileged scorer of frozen training targets. Expose gold only to the explicit oracle comparison."""
from cl_transport import *
from cl_delta import data,wording,default
from cl_address import load
from cl_delta_report import save,DEST
import argparse,json

def parent(ds,m,s):
    records=list(ROOT.glob(f'runs/teacher_{ds}_{m}_{s}_*/complete.json'))
    assert len(records)==1,(ds,m,s,len(records))
    prev=records[0].parent;d=load(records[0])
    assert d['hashes']['targets']==sha(prev/'targets.npz')
    assert d['board'] and sha(prev/'code/cl_transport.py')==sha(ROOT/'src/cl_transport.py')
    return prev,d
def gold(ds,s,log,boards):
    corpus={x[0]:x for x in data(ds,s,'new','train')}
    classes=[];fallback=[];slot=[]
    for item in boards:
        text,observed,uid,role,tag=log[item['index']]
        assert tag=='default' and role=='live'
        x=corpus[uid]
        assert default(x)==observed
        correct=wording(x[2]['labels'][x[3]])
        _,keys,actions,_=inspect_prompt(item['text'])
        j=keys.index(correct)if correct in keys else -1
        y=actions[j]if j>=0 else observed
        classes.append(y);fallback.append(observed);slot.append(j)
    return np.array(classes),np.array(fallback),np.array(slot)
def validate(ds,m,s):
    prev,d=parent(ds,m,s)
    assert all(sha(prev/(key+'.npz'))==val for key,val in d['hashes'].items())
    h,rows=schedule(ds,s)
    assert fp(h)==d['log'] and fp(rows)==d['board']
    with np.load(prev/'teacher.npz')as t:
        p=dict(t)
    target,z=targets(rows,h,p)
    with np.load(prev/'targets.npz')as t:
        assert all(np.allclose(v,t[k],atol=1e-12,rtol=0.) for k,v in target.items())
    with np.load(prev/'diagnostics.npz')as t:
        for k,v in z.items():assert np.allclose(v,t[k],atol=1e-12,rtol=0.),k
    y,base,slot=gold(ds,s,h,rows)
    target['oracle']=np.eye(3)[y]
    tv=.5*np.abs(z['actual']-z['extrapolated']).sum(-1)
    teacher=np.argmax(z['actual'],axis=-1)
    # Distance to an exact additive response on the fitting probes. Diagnostic only.
    mtx=allocate(rows)
    pred=z['intercept'][:,None,:]+apply(z['q'][:,None,:],mtx)
    train_tv=.5*np.abs(pred-p['block']).sum(-1).mean(-1)
    ans=[]
    for kind,k in [('all',z['valid']),('relevant',slot>=0),('flip',base!=y),('confirm',(slot>=0)&(base==y)),('unrelated',(slot<0)&z['valid']),('no_donor',~z['valid'])]:
        if not k.any():continue
        common=dict(ds=ds,model=m,seed=s,scope=kind,n=int(k.sum()),teach_wrong=float((teacher[k]!=y[k]).mean()),
             qmass=z['q'][k].sum(1).mean(),cmass=z['cy'][k].sum(1).mean(),fit_tv=train_tv[k].mean(),test_tv=tv[k].mean(),
             test_accuracy=float(np.mean(z['extrapolated'][k].argmax(-1)==teacher[k])),
             projected=float(np.mean((np.abs(z['raw'][k]-z['q'][k])>1e-6).any(-1))))
        for name,v in target.items():
            ans.append(dict(**common,method=name,mass=v[k,y[k]].mean(),accuracy=float((v[k].argmax(1)==y[k]).mean()),
                changes=float((v[k].argmax(1)!=base[k]).mean()),brier=((v[k]-np.eye(3)[y[k]])**2).sum(1).mean()))
    print(ds,s,'n_exceptions',int((y!=base).sum()),'per-method accuracy',[(x['method'],round(x['accuracy'],3))for x in ans if x['scope']=='all'])
    return ans
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',default='olmo1');a=p.parse_args()
    rows=[v for ds in DSETS for s in SEEDS for v in validate(ds,a.model,s)]
    save(DEST/('transport_'+a.model)/'fidelity.csv',rows)
