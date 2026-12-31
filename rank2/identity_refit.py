"""Historical choice instability and paired sensitivity for the three archive study."""
import json,os,sys
from pathlib import Path
import numpy as np
from rank2.identity_verify import Shared,TARGET,SEED,REFIT,REFIT_SEED,proof
from rank2.identity_data import read,ROOT,LOCK,SOURCES,sha
from rank2.identity_assess import strata
from rank2.identity_fit import decision
from rank2.route import center
from rank2.mt_eval import Calibrator,choose,normalize,top
from rank2.mt_inference import Resampling,interval
from rank2.menu import offsets
from rank2.decision import save

KEYS=['H','P','O','F','target','H-P','O-P','O-H','F-P','mix_cost']
def row_weights(base,table):
    u=table.groups
    ix=np.searchsorted(base.groups,u)
    assert np.array_equal(base.groups[ix],u)
    return np.vstack([table.w,normalize(base.exp[:,ix]*table.w[None])])

def evaluate(top0,y,w):
    z=np.sum(top0*y,axis=-1)
    return np.sum(z*w,axis=-1)

def fit(a,b,W,A,record):
    y=a.y
    mu=W@y
    h=choose(mu)
    J=len(a.judges)
    X=a.scores
    p=np.column_stack([Calibrator(X[:,:,i],y).optimize(W)[0] for i in range(J)])
    px=choose(p)
    fx=choose(W@np.einsum('ntj,nt->nj',top(X),y))
    assert (h[0],px[0],fx[0])==(record['system'],record['choices']['Pair'],record['choices']['Full'])
    assert np.max(np.abs(p[0]-record['training']['Pair']))<1.e-10
    v=b.w
    B=b.scores
    z=b.y*100
    T=top(B)
    def outcomes(H,P,O,F,Q):
        assert abs(H-P-(H-Q)+(P-Q))<1.e-8
        return [H,P,O,F,P-Q,H-P,O-P,O-H,F-P,H-Q]
    sample=np.empty((len(W),3,len(KEYS)))
    original=None
    for i,(w,a0) in enumerate(zip(W,A)):
        j=px[i]
        corrected,_=offsets(X[:,:,j],B[:,:,j],y,w)
        co=top(corrected[:,:,None])[:,:,0]
        cp=T[:,:,j]
        actions=np.dstack([np.broadcast_to(z[0]*0,z.shape),cp,co,T[:,:,fx[i]]])
        actions[:,h[i],0]=1.
        if i==0:original=actions
        for variant,(act,weight) in enumerate(((actions,v),(original,a0),(actions,a0))):
            vals=weight@np.einsum('ntj,nt->nj',act,z)
            q=(weight@act[:,:,1])@(weight@z)
            sample[i,variant]=outcomes(*vals,q)
    assert np.ptp(sample[0],axis=0).max()<1.e-10
    picks={}
    for name,ids,d in [('H',h,len(a.systems)),('P',px,J),('F',fx,J)]:
        picks[name]=dict(selected=int(ids[0]),change=float((ids[1:]!=ids[0]).mean()),
            histogram=np.bincount(ids[1:],minlength=d).tolist())
    picks['agree']=float(np.mean(px[1:]==fx[1:]))
    return sample,picks

def reduction(arr):
    # Differences relative to the same center. The interaction is calculated
    # from matched historical-only, assessment-only and joint replicates.
    assert arr.shape==(REFIT+1,3,len(KEYS))
    out={};d=arr[1:]
    for j,k in enumerate(KEYS):
        truth=arr[0,0,j]
        l,r,u=d[:,:,j].T
        interact=u-l-r+truth
        vals=dict(history=l,assessment=r,joint=u,interaction=interact)
        out[k]={'estimate':float(truth)}
        for t,x in vals.items():out[k][t]=dict(mean=float(x.mean()),sd=float(x.std(ddof=1)),ci=interval(x),
            positive=float((x>1.e-10).mean()),negative=float((x< -1.e-10).mean()))
    return out

def task(src):
    proof()
    select=Shared(history=True,short=True)
    assess=Shared(short=True)
    pairs=read(src,True)
    chosen=json.loads(LOCK[src].read_text())['panels']
    root=Path(os.environ['RANK_PRIVATE'])
    result={};draws={}
    for k,(a,b) in sorted(pairs.items()):
        assert chosen[k]['history']==a.desc() and chosen[k]['future']==dict(b.desc(),labels=None)
        arr,picks=fit(a,b,row_weights(select,a),row_weights(assess,b),chosen[k])
        result[k]=dict(task=b.task,picks=picks,effects=reduction(arr))
        draws[k]=arr
        print('refit',src,k,flush=True)
    f=root/f'refit_{src}.npz'
    np.savez(f,**draws)
    save(root/f'refit_{src}.json',dict(job=os.environ['SLURM_JOB_ID'],source=src,code=sha(Path(__file__)),
        proof=sha(TARGET),seed=REFIT_SEED,draws=REFIT,records=result,outputs=sha(f)))
    print('PASS',src,len(result))

def aggregate(*jobs):
    proof()
    assert len(jobs)==len(SOURCES)
    snapshots={};data={};pins={}
    for src,job in zip(SOURCES,jobs):
        root=ROOT/'.bench/rank2'/job
        source=root/f'refit_{src}.json'
        z=json.loads(source.read_text())
        assert z['code']==sha(Path(__file__)) and z['proof']==sha(TARGET)
        assert z['job']==job and z['source']==src and z['seed']==REFIT_SEED and z['draws']==REFIT
        assert len(z['records'])==SOURCES[src]
        f=root/f'refit_{src}.npz'
        assert z['outputs']==sha(f)
        with np.load(f) as parts:
            assert set(parts.files)==set(z['records'])
            for k,a in parts.items():
                assert reduction(a)==z['records'][k]['effects']
                data[k]=a
        snapshots.update(z['records'])
        pins[src]=dict(job=job,report=sha(source),draws=sha(f))
    main=json.loads((ROOT/'rank2/evidence/identity_assess.json').read_text())
    targets=strata(snapshots)
    out={}
    for key,q in targets.items():
        out[key]=r=reduction(sum(v*data[name] for name,v in q.items())/sum(q.values()))
        for k in KEYS[4:]:
            original=main['summary'][key]['effects'][k]['estimate']
            assert abs(original-r[k]['estimate'])<1.e-8
    z=dict(job=os.environ['SLURM_JOB_ID'],draws=REFIT,seed=REFIT_SEED,assessment_seed=SEED,proof=sha(TARGET),
        pins=pins,code=sha(Path(__file__)),summary=out,records=snapshots)
    save(Path(os.environ['RANK_PRIVATE'])/'identity_refit.json',z)
    print('PASS',len(snapshots))

def synthetic(seed=231254):
    from rank2.identity_data import Table
    rng=np.random.default_rng(seed)
    def example(id0):
        return Table('x','x',list('0123456789'),list('abc'),np.arange(12)+id0,np.arange(12)//2+id0,
            rng.integers(0,4,size=(12,10,3)).astype(float),rng.integers(0,2,size=(12,10)).astype(float))
    a,b=example(0),example(50)
    blind=b.subset(np.ones(len(b.ids),bool));blind.y=None
    def res(d,random):
        return row_weights(Resampling({0:d},REFIT,random),d)
    # The forecast salt expects strings just as in the real split.
    a.groups=a.groups.astype(str);b.groups=blind.groups=b.groups.astype(str)
    record=decision(a,blind)
    w=res(a,1);v=res(b,2)
    m,p=fit(a,b,w,v,record)
    check=reduction(m)
    fixed=np.stack([(v[1:]@b.y[:,record['system']])*100],1)
    assert np.max(abs(m[1:,1,0]-fixed[:,0]))<1.e-10
    assert np.max(abs(m[:,:,6]-m[:,:,5]-m[:,:,7]))<1.e-9
    assert json.dumps(check,allow_nan=False)
    print('PASS',seed,REFIT,len(check))
if __name__=='__main__':
    if sys.argv[1]=='test':synthetic()
    elif sys.argv[1]=='join':aggregate(*sys.argv[2:])
    else:task(sys.argv[1])
