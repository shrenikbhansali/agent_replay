"""Private scoring of already made elections. No new rule is returned to the learner."""
from credit432 import ROOT,OUT,DIR,VAULT,PRIMARY,REF,CELLS,WAYS,SIZES,SEEDS,name,marks,locked,receipts,compute,group,np
from split432 import read,write,sha
from queryoracle import lookup,checks
from querystats import csvfile,dump
from log423 import price
from collections import defaultdict
import csv,sys,itertools
FINAL=DIR/'truth'
def replay():
    doc=read(DIR/'decided.json')
    assert doc['src']==marks()and doc['posts']==locked()and doc['receipts']==receipts()
    p=DIR/'mc.json';f=DIR/'predictions.csv'
    assert sha(p)==doc['seeds']and sha(f)==doc['predicted']and read(p)['checks']==doc['posts']
    scores,C=compute(read(p)['seeds'])
    with f.open()as v:
        assert list(csv.DictReader(v))==[{k:str(v)for k,v in r.items()}for r in scores]
    assert C==doc['elected']
    return {(r['size'],r['seed'],r['way'],r['arm']):r for r in scores},C
def references(g,t,x):
    assert checks('7',6)==read(VAULT/str(g.k)/'receipt.json')['files']
    b=g.b
    Y={u:[price(u,j,t,x)for j in b.ms[u]['pair']]for u in b.ids}
    assert all(sum(z)<=1 for z in Y.values())
    for u,i,y in g.L:
        assert price(u,i,t,x)==y
        assert b.ms[u]['pair'][g.J.get(u,[0])[0]]==i
    return Y
def assess(g,Y,R,elected):
    b=g.b;I=g.r['ids'];T=g.T
    assert I[:g.n]==list(g.J)
    check={u:i for i,u in enumerate(I)}
    assert len(I)==4460 and all(len(Y[u])==2 for u in I)
    M=np.array([Y[u]for u in I],int)
    positions=np.arange(len(I));allrows=positions[:g.n]
    pending=allrows[T]
    A={k:np.array(v,int)for k,v in g.r['deploy'].items()}
    answer={k:M[positions,v]for k,v in A.items()}
    base=answer[REF];tested=~T
    assert np.array_equal(M[allrows[tested],g.idx[tested]],g.y[tested])
    val=np.array([sum(Y[u])for u in b.T],int)
    def dev(v):return np.array([v[check[u]]if u in check else sum(Y[u])for u in b.T],int)
    D={k:dev(v)for k,v in answer.items()}
    assert np.all(D[PRIMARY]<=val)
    singles=sum(sum(Y[u])for u in b.U if len(Y[u])==1)
    pilot=sum(y for _,_,y in g.L)
    assert pilot==singles+int(g.y[tested].sum())
    trialA=int(base[:g.n][tested].sum())+singles
    fullA=singles+int(base[:g.n].sum())
    poss=sum(sum(Y[u])for u in b.U)
    goal=int(base[pending].sum())
    assert goal+trialA==fullA
    rows={}
    for arm,v in answer.items():
        p=R[g.s,g.k,g.w,arm]
        diff=v-base
        gain=int(diff[pending].sum())
        chosen=int(v[pending].sum())
        assert chosen==gain+goal
        over=p['s']-gain
        assert p['k']==int(A[arm][pending].sum())and abs(over)<=p['d']
        improved=int((diff[pending]>0).sum());lost=int((diff[pending]<0).sum())
        assert improved-lost==gain
        # Independently reconstruct every vote and prediction error.
        pred=np.zeros(g.n,int)
        if g.w=='all':
            pred[g.y==0]=1-2*g.idx[g.y==0]
        else:
            idx=np.array([bool(held)for j,held in g.J.values()])&tested
            pred[idx]=(2*g.idx[idx]-1)*(2*g.y[idx]-1)
        pred*=A[arm][:g.n]
        assert p['s']==int(pred.sum())
        errors=pred.copy();errors[T]-=diff[pending]
        assert np.all(abs(errors)<=1)and int(errors.sum())==over
        service=pilot+chosen
        dd=D[arm]-D[REF]
        rows[arm]=dict(**p,gain=gain,gain_rate=gain/max(len(pending),1),wins=improved,losses=lost,err=over,
            errorsteps=int(abs(errors).sum()),abs_err=p['est_abs']-chosen,
            cover=int(p['low']<=gain<=p['high']),falsegate=int(p['approve']and gain<=0),
            pilot=pilot,pilot_base=trialA,explore=pilot-trialA,n=len(b.U),nvalid=len(g.L)+len(pending),
            attainable=poss,pending_possible=int(M[pending].sum()),pending_A=goal,pending_hits=chosen,
            queue=service,queue_A=fullA,queue_gain=service-fullA,
            dev_n=len(val),dev_possible=int(val.sum()),dev_hits=int(D[arm].sum()),dev_gain=int(dd.sum()))
    champ=max(rows,key=lambda a:rows[a]['gain'])
    fixed=max((REF,'other'),key=lambda a:rows[a]['gain'])
    ee=dict(elected,oracle_post=champ,oracle_pair=fixed)
    chosen=[]
    for rule,a in ee.items():
        z=rows[a]
        chosen.append(dict(rule=rule,**z,regret=rows[champ]['gain']-z['gain'],fixedgap=z['gain']-rows[fixed]['gain']))
    print('outcome',g.s,g.k,g.w,{k:rows[PRIMARY][k]for k in ('s','low','high','gain','approve','pilot','explore','dev_gain')},
        'oracle',champ,rows[champ]['gain'],flush=True)
    F={**D,'possible':val}
    for rule,a in ee.items():F['elect_'+rule]=D[a]
    F.update({k+'-A':v-D[REF]for k,v in list(F.items())if k!=REF})
    for prev in ('B_DM','M_DM','structure','only_D','all','D_D','D_M','chooseCV','chooseTrain'):
        F[PRIMARY+'-'+prev]=D[PRIMARY]-D[prev]
    path=FINAL/(name(g.s,g.k,g.w)+'.npz')
    np.savez_compressed(path,ids=b.T,**F)
    return list(rows.values()),chosen,F
def run():
    from choose434 import proof,DIR as RANKDIR
    assert read(RANKDIR/'elected.json')['files']==proof()
    R,C=replay()
    t,x=lookup('7',6)
    FINAL.mkdir(exist_ok=True)
    results=[];decisions=[];dev=defaultdict(list);DB=None
    for s,k,w in CELLS:
        g=group(s,k,w)
        Y=references(g,t,x)
        rows,choices,F=assess(g,Y,R,C[name(s,k,w)])
        results.extend(rows);decisions.extend(choices)
        b=g.b;db=np.array([b.W[u]['db']for u in b.T])
        assert len(set(db))==28 and set(db).isdisjoint({b.W[u]['db']for u in b.U})
        if DB is None:DB=db
        else:assert np.array_equal(DB,db)
        for key,v in F.items():dev[s,w,key].append(v)
    groupkeys={(r['size'],r['seed'],r['arm'])for r in results}
    scoremap={(r['size'],r['seed'],r['way'],r['arm']):r for r in results}
    assert len(R)==len(results)==len(scoremap)
    for s,k,a in groupkeys:
        v,u=[scoremap[s,k,w,a]for w in WAYS]
        for f in ('pilot','pilot_base','pending','pending_A','queue_A'):assert v[f]==u[f]
        if a in (REF,'first','typed','other'):
            assert v['queue']==u['queue']and v['dev_hits']==u['dev_hits']
    csvfile(FINAL/'results.csv',results);csvfile(FINAL/'service.csv',decisions)
    for s in SIZES:
        z={w+'_'+key:np.stack(L).mean(0)for (m,w,key),L in dev.items()if s==m}
        assert all(len(L)==len(SEEDS)for L in dev.values())
        for key in [PRIMARY,'structure','B_DM','M_DM','all']+['elect_'+c for c in next(iter(C.values()))]:
            z['release_'+key]=z['all_'+key]-z['half_'+key]
        d=dump(FINAL,'dev_'+s,DB,np.ones(len(DB),bool),z)
        for key in ('all_'+REF,'all_'+PRIMARY,'all_'+PRIMARY+'-A','release_'+PRIMARY,'release_elect_point'):
            print('dev',s,key,[round(d[key][k]*100,3)for k in ('mean','low','high')],flush=True)
    print('checked',len(results),len(decisions),write(FINAL/'done.json',dict(locked=sha(DIR/'decided.json'),
        grade=sha(ROOT/'src'/'grade432.py'),refs=checks('7',6),files={p.name:sha(p)for p in sorted(FINAL.iterdir())if p.suffix in ('.npz','.csv')})),flush=True)
if __name__=='__main__':run()

