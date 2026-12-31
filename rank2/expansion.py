"""Predeclare a top-four screen and retain the incumbent at every width.

The menu order, judge, grades and response-level scores are fixed. For each
available prefix the winner is the first maximum, including all exact ties.
"""
from pathlib import Path
import hashlib,json,os,sys
from math import comb
import numpy as np
from rank2.identity_data import read,ROOT,DIR,SOURCES,LOCK,sha
from rank2.identity_fit import fold_ids,pair,order_digest,deploy
from rank2.identity_verify import Shared,proof,TARGET,DRAWS,SEED
from rank2.mt_eval import choose,top,rank_matrix
from rank2.menu import primary,historical
from rank2.route import center
from rank2.decision import save
PLAN=ROOT/'prereg/rank2_expansion_v1.md'
PLAN_SHA='53b1f9f57acfa491d67f5ef07fb696f0ab736dc0196c008437b8974a12b2e7f3'
AUX=ROOT/'prereg/rank2_identity_aux.json'
SEAL=ROOT/'prereg/rank2_expansion_forecast.json'
PRIMARY=['bbh','korbench','finqa','medqa','kandk']
CLEAN=['bbh','medqa','kandk']
EXPOSED=['humaneval','mbpp']
ACTIONS=('H','S','A')
BASIS=[0,3,-1]
METHODS=('Pair','Full','PairOffset','Borda')
GAPS=['S-A','S-H']
def token(x):
    return hashlib.sha256(np.ascontiguousarray(x,dtype='<i4').tobytes()).hexdigest()

def order(a):
    return np.argsort(-historical(a.w@a.y,1)[0])

def winners(order,score):
    n,t=score.shape
    assert len(order)==t and np.isfinite(score).all()
    v=score[:,order]
    beats=np.ones((n,t),bool)
    beats[:,1:]=v[:,1:]>np.maximum.accumulate(v[:,:-1],axis=1)
    idx=np.maximum.accumulate(np.arange(t)*beats,axis=1)
    assert np.array_equal(idx[:,-1],v.argmax(1))
    return order[idx]

def grade(y,u):
    return np.take_along_axis(y,u,axis=1)

def random_control(order,score):
    """Per-system choice under random availability of 4, and H plus 3."""
    n,t=score.shape
    idx=order[np.argsort(-score[:,order],axis=1,kind='stable')]
    rank=np.argsort(idx,axis=1)
    h=order[0]
    rnd=rank_matrix(t)[3][rank]
    m=comb(t-1,3)
    earlier=np.array([comb(t-2-r,2)/m if r<t-1 else 0. for r in range(t)])
    force=(rank<rank[:,h,None])*earlier[rank]
    force[:,h]=np.array([comb(t-1-r,3)/m for r in rank[:,h]])
    assert abs(rnd.sum(1)-1).max()<1.e-10 and abs(force.sum(1)-1).max()<1.e-10
    return rnd,force

def rates(g,x):
    _,ix,size=np.unique(g,return_inverse=True,return_counts=True)
    f=np.zeros((len(size),x.shape[1]))
    np.add.at(f,ix,x)
    return f/size[:,None]

def gap(x):
    return np.stack((x[...,1]-x[...,2],x[...,1]-x[...,0]),axis=-1)

def share(u,w,t):
    return np.stack([np.bincount(u[:,j],w,minlength=t) for j in range(u.shape[1])])

def recommend(v):
    return ACTIONS[int(choose(np.array(v)))]

def forecast(a,b,lock):
    """Use only historical grades, future item weights and scores."""
    assert b.y is None and a.desc()==lock['history'] and b.desc()==lock['future']
    seq=order(a);j=lock['choices']['Pair']
    assert int(seq[0])==lock['system'] and j==pair(a)
    s,slopes=primary(a.scores,a.y,b.scores,a.w,lock['choices'])
    assert {k:order_digest(x) for k,x in s.items()}==lock['orders']
    hashes={k:token(winners(seq,x)) for k,x in s.items() if k in METHODS or k.startswith('Raw')}
    us=winners(seq,s['Pair'])[:,BASIS]
    hs=winners(seq,a.scores[:,:,j])[:,BASIS]
    g=grade(a.y,hs)
    train=a.w@g
    t=len(seq)
    diff=share(us,b.w,t)-share(hs,a.w,t)
    mu=a.w@a.y
    move=train+diff@mu
    fold=fold_ids(a)
    cv=np.full_like(g,np.nan)
    for f in np.unique(fold):
        sub=a.subset(fold!=f)
        i=pair(sub)
        cv[fold==f]=grade(a.y[fold==f],winners(order(sub),a.scores[fold==f,:,i])[:,BASIS])
    assert np.isfinite(cv).all()
    values={'Training':train,'CV':a.w@cv,'Zero':np.zeros(3),'Shares':move}
    forecasts={k:dict(payoff=(100*y).tolist(),gaps=(100*gap(y)).tolist(),choose=recommend(y))
               for k,y in values.items()}
    # Binary endpoints: O uses the original uniform tie treatment.
    score=center(a.scores[:,:,j])
    residual=score-a.w@score
    resolution=slopes[j]*np.sqrt(a.w@(residual**2).mean(1))
    margin=mu[seq[0]]-mu[seq[1]]
    original=lock['forecast']['gaps']
    switch=dict(Resolution=bool(margin>=resolution),Margin=bool(margin>=.05))
    for key in ('Training','CV'):
        hp,op=original[key]
        switch[key]=bool(hp>=op)
    r=rates(a.groups,gap(g))
    assert np.allclose(r.mean(0),gap(train))
    return dict(task=a.task,order=seq.tolist(),judge=int(j),hashes=hashes,
                plan=forecasts,lead=100.*float(margin),resolution=100.*float(resolution),
                choose_H=switch,counts=[len(r),len(set(b.groups))],
                variance=r.var(0,ddof=1).tolist(),discordance=(a.w@abs(gap(g))).tolist())

def power(forecasts,tasks):
    parts=[forecasts[k] for k in tasks]
    n=np.array([p['counts'][1] for p in parts])
    var=np.array([x['variance'] for x in parts])
    coef=100*(1.6448536269514722+1.2815515655446004)/len(parts)
    def mde(v):
        return (coef*np.sqrt(np.sum(v/n[:,None],axis=0))).tolist()
    out=dict(empirical=mde(var),linked=int(n.sum()))
    for rate in [.05,.15,.30,1.]:
        out[str(rate)]=mde(np.full_like(var,rate))
    return out

def aux_grades():
    return json.loads(LOCK['rbench'].read_text())['panels']

def pins():
    proof()
    assert sha(PLAN)==PLAN_SHA
    return {str(x.relative_to(ROOT)):sha(x) for x in [PLAN,AUX,TARGET,Path(__file__).resolve(),ROOT/'rank2/identity_aux.py',ROOT/'rank2/expansion_assess.py']}

def obtain():
    from rank2.identity_aux import read_tables,restrict,metadata
    lock=json.loads(AUX.read_text())
    assert lock['meta']==metadata() and lock['sealed'] is True
    z=lock['panels']
    names=PRIMARY+EXPOSED
    cases,systems,_=read_tables(aux_grades())
    assert set(cases)==set(names+['mmlupro','livecodebench'])
    result={}
    for k in names:
        a,b=cases[k]
        assert a.systems==systems==b.systems and b.y is None
        # Replicate identity_aux.replay's exact ndarray indexing, even for
        # the full 20. Preserve its order hashes including near-zero ties.
        l=z[a.name]
        before=primary(a.scores,a.y,b.scores,a.w,l['choices'])[0]
        print('different before common indexing',k,[key for key,x in before.items()
              if order_digest(x)!=l['orders'][key]],flush=True)
        result[k]=forecast(restrict(a,systems),restrict(b,systems),l)
        print('sealed',k,flush=True)
    return dict(pins=pins(),forecast=result,power=power(result,PRIMARY),gaps=GAPS,sealed=True)

def run():
    paths=pins()
    result=obtain()
    assert paths==result['pins']
    save(Path(os.environ['RANK_PRIVATE'])/SEAL.name,dict(job=os.environ['SLURM_JOB_ID'],**result))
    print('PASS',len(result['forecast']),result['power'])
if __name__=='__main__':run()
