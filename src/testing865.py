"""Test per-tool readout and resulting repair on the fixed 747 population."""
import sqlite3,os,sys,collections,itertools
import check864 as source
import repair862 as policy
from repair862 import ROOT,Path,load,sha,hx,put,stream,gate,FITS,train,rank,read,write
import numpy as np
OUT=ROOT/'results/program/865'
RULES=('blank','norm','raw','prior','center','adjust','twin')
def interval(r):
    assert len(r)==10001 and np.isfinite(r).all()
    lo,hi=np.quantile(r[1:],[.025,.975])
    return dict(value=r[0],lo=lo,hi=hi)
def collect(m,draws,kind):
    packs=[];cert={};names=None
    for d in draws:
        z,cert[kind+d]=source.access(m,kind+d)
        x=source.load(source.source.loc(m))['info'][kind]['names']
        if names is None:names=x
        assert x==names
        packs.append(z)
    scores={k:np.stack([z['scores'][k]for z in packs])for k in RULES}
    choices={k:np.stack([z['bits'][k]for z in packs])for k in RULES}
    assert all(np.all(choices[k]==np.where(u>=0,1,-1))for k,u in scores.items())
    assert len(names)==len(set(names))==50
    return names,cert,scores,choices
def roc(q,truth,w):
    # Resample positives and negatives at once through the joint pair weights.
    # At all draws each fit has 1/2 mass of either sign.
    assert q.ndim==3 and q.shape[1:]==truth.shape and q.shape[2]==w.shape[1]
    assert np.allclose(w@(truth.T>0),.5)
    v=q[:,:,:,None]-q[:,:,None,:]
    ij=(truth[:,:,None]>0)&(truth[:,None,:]<0)
    wins=((v>0)+.5*(v==0))*ij[None]
    avg=4*wins.mean(axis=(0,1))
    return ((w@avg)*w).sum(axis=1)
def checkroc():
    y=np.array([[1,-1,1,-1],[-1,1,-1,1]])
    w=np.array([[1,1,1,1],[2,2,0,0],[0,0,2,2]])/4
    assert np.allclose(roc(y[None],y,w),1)
    assert np.allclose(roc(-y[None],y,w),0)
    assert np.allclose(roc(np.zeros((2,2,4)),y,w),.5)
    z=y.copy();z[:,2:]*=-1
    assert np.allclose(roc(z[None],y,w),[.5,1,0])
def evaluate(m):
    draws='123'if m=='olmo7'else'1'
    block={kind:collect(m,draws,kind)for kind in 'OA'}
    prior=policy.OUT/m
    pc=load(prior/'checked.json')
    assert all(sha(prior/(k+'.csv'))==s for k,s in pc['files'].items())
    known={(r['kind'],r['part'],r['rule']):r for r in read(prior/'means.csv')if r['search']=='E'}
    options,fingerprint=gate.access();keys=sorted(options)
    info,pair,raw,_,received=policy.data(m,draws,keys)
    assert pc['source']==received and pc['decisions']==fingerprint
    archive,_=rank.queries()
    results=collections.defaultdict(list);certs={}
    amap={v:train.assignments(v)for v in FITS}
    practiced=sorted(amap[FITS[0]])
    assert len(practiced)==36 and all(sorted(amap[v])==practiced for v in FITS)
    assert all(pair[k]==(row['stage'],row['pair'])for k,row in amap[FITS[0]].items())
    truth=np.array([[amap[v][k]['sign']for k in practiced]for v in FITS])
    assert np.all(truth.sum(0)==0)and np.all(truth.sum(1)==0)
    for kind,(names,cert,scores,bits)in block.items():
        certs.update(cert)
        assert set(names)==set(pair)
        base=dict(model=m,kind=kind,seeds=len(draws))
        sub=[names.index(a)for a in practiced]
        tbl=np.array([names.index(hx(archive[options[k]['E']['source']]['action']))for k in keys])
        # The memory search is fixed across all estimators, independent of reference and outputs.
        logged=np.array([[options[k]['E']['choice'][v]for v in FITS]for k in keys])
        for panel in ['all','1','2','3']:
            apis=[a for a in practiced if panel=='all'or str(pair[a][0]+1)==panel]
            sel=[practiced.index(a)for a in apis]
            _,w=policy.matrix(apis,pair,apis,{a:a for a in apis})
            y=truth[:,sel]
            for h in RULES+('B',):
                k='blank'if h=='B'else h
                x=scores[k][:,:,:][:,:,sub][:,:,sel];p=bits[k][:,:,sub][:,:,sel]
                if h=='B':
                    x=np.broadcast_to(x[:,6:7],(len(draws),6,len(sel)))
                    p=np.broadcast_to(p[:,6:7],x.shape)
                else:x=x[:,:6];p=p[:,:6]
                assert np.all(p==np.where(x>=0,1,-1))
                z=(p==y[None])
                acc=w@z.mean(axis=(0,1))
                tpr=2*w@(z&(y[None]>0)).mean(axis=(0,1))
                tnr=2*w@(z&(y[None]<0)).mean(axis=(0,1))
                auc=roc(x,y,w)
                assert np.allclose(acc,(tpr+tnr)/2)
                if h=='B':assert np.allclose(acc,.5)and np.allclose(auc,.5)
                for metric,r in [('accuracy',acc),('AUROC',auc),('TPR',tpr),('TNR',tnr),('ties',w@(x==0).mean(axis=(0,1)))]:
                    results['decode'].append(dict(**base,panel=panel,apis=len(apis),rule=h,metric=metric,**interval(r)))
                if panel=='all':
                    for i,d in enumerate(draws):
                        for j,v in enumerate(FITS):
                            results['decodefit'].append(dict(**base,draw=d,fit=v,rule=h,accuracy=z[i,j].mean(),
                                auc=roc(x[i:i+1,j:j+1],y[j:j+1],w[:1])[0]))
        arr=raw[kind][...,0]
        minus,plus=arr[:,:,:6,0],arr[:,:,:6,1]
        q={k:np.transpose(bits[k][:,:6,tbl],(2,0,1))for k in RULES}
        q['inverse']=-q['blank'];q['route']=np.broadcast_to(logged[:,None,:],minus.shape)
        assert all(z.shape==minus.shape and np.all(abs(z)==1)for z in q.values())
        def pick(z):return np.where(z>0,plus,minus)
        cases={k:pick(z)for k,z in q.items()}
        cases.update(plus=plus,minus=minus,half=(plus+minus)/2,Bhalf=np.broadcast_to(arr[:,:,6:7,:].mean(-1),plus.shape))
        assert np.all(cases['blank']+cases['inverse']==plus+minus)
        for part in ('all','paired','novel'):
            selected={key:a for key,(a,n)in info.items()if part=='all'or (a in practiced and (part=='paired'or n))}
            apis=sorted(set(selected.values()))
            assert (len(apis),len(selected))=={'all':(50,1169),'paired':(36,833),'novel':(24,176)}[part]
            avg,w=policy.matrix(apis,pair,keys,selected)
            sim={h:w@(avg@u.reshape(len(keys),-1))for h,u in cases.items()}
            sim['best']=np.maximum(sim['plus'],sim['minus'])
            for name in ['route','plus','minus','half','Bhalf','best']:
                old=known[kind,part,name]
                for k,r in interval(sim[name].mean(1)).items():assert abs(r-float(old[k]))<1e-10
            for k,u in sim.items():
                rec=dict(**base,part=part,apis=len(apis),n=len(selected),rule=k)
                results['means'].append(dict(**rec,**interval(u.mean(1))))
                for l,(d,v)in enumerate(itertools.product(draws,FITS)):
                    results['fits'].append(dict(**rec,draw=d,fit=v,value=u[0,l]))
                if k in q:
                    agree=(q[k]==q['route']).mean(axis=(1,2))
                    results['route'].append(dict(**rec,**interval(w@(avg@agree))))
                for other in ('route','best','Bhalf','half','blank'):
                    if k!=other:results['effects'].append(dict(**rec,baseline=other,**interval((u-sim[other]).mean(1))))
        print('checked',m,kind,flush=True)
    target=OUT/m;target.mkdir(parents=True,exist_ok=False)
    files={k:write(target/(k+'.csv'),v)for k,v in results.items()}
    print('sealed',m,put(target/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],files=files,
            source=sha(prior/'checked.json'),evidence=certs,code=sha(Path(__file__)))),flush=True)
if __name__=='__main__':
    os.umask(0o077);checkroc()
    for m in sys.argv[1:]:evaluate(m)
