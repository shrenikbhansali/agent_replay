"""Estimate the frozen changes using submitted identities and grades. No reference answer access."""
from check428 import ROOT,HERE,REPS,RATES,ARMS,MASKS,read,write,sha,get,approved,pub,label,confirm,checkpath,marks,np
from reject422 import summary
from tilt426 import homogeneous
from querystats import csvfile
from pathlib import Path
import sys,os,math,itertools
VAULT=ROOT/'.bench'/'duel428'
FINAL=HERE/'tests'
MAIN='111'
SETTINGS=tuple(itertools.product(('7','1'),('h','m')))
SYSTEMS=MASKS+ARMS[1:]
INTERACT={
    'joint_minus_parts':{'111':1,'100':-1,'010':-1,'001':-1,'000':2},
    'weight_by_external':{'111':1,'011':-1,'100':-1,'000':1},
    'rules_by_retrieval':{'111':1,'101':-1,'110':-1,'100':1},
    'triple':{x:(-1)**(x.count('0'))for x in MASKS}}
def hashes():
    return {p:sha(ROOT/'src'/p)for p in ('credit428.py','log428.py','reject422.py','tilt426.py','querystats.py')}
def receipts():
    return {f'{a}_{r}':sha(VAULT/f'{a}_{r}'/'receipt.json')for a in ('h','m')for r in REPS}
def allchecks():
    out={}
    for m,a in SETTINGS:
        for r,q in itertools.product(REPS,RATES):
            path=checkpath(m,a,r,q)
            z=read(path);assert z['files']==marks(a)
            assert z['release']==sha(pub(m,a,r,q))
            out[label(m,a,r,q)]=sha(path)
    assert len(out)==144
    return out
def codes(m,a,r,q):
    f,doc,c=confirm(m,a,r,q)
    pairs={};free={}
    for arm in ARMS:
        path=f/(arm+'.json')
        assert sha(path)==doc['models'][arm]['actions']
        table=read(path)
        for tag,x in table['options'].items():
            key=tag if arm=='hit'else arm
            pairs[key]=np.array(x,int)
            assert len(x)==doc['total']and set(x)<={0,1}
        free[arm]=table['free']
    assert tuple(pairs)==SYSTEMS and not pairs['000'].any()
    return pairs,free
def feedback(m,a,r,q,z):
    f=VAULT/f'{a}_{r}'
    meta=read(f/'receipt.json')
    assert meta['source']==sha(ROOT/'src'/'log428.py')
    assert meta['tape']==sha(f/'coins.json')
    assert meta['files'][label(m,a,r,q)]['hash']==sha(pub(m,a,r,q))
    ticket=read(f/'coins.json');I=z['train']
    assert list(ticket)==I and min(ticket.values())>=0 and max(ticket.values())<100
    assert all(z['menu'][u]['kind']!='only'for u in I)
    submitted=np.array([int(ticket[u]>=q)for u in I])
    wins=approved(m,a,r,q,z)
    assert all(('B'if j else 'A')==wins[u]for u,j in zip(I,submitted)if u in wins)
    return submitted,np.array([u in wins for u in I])
def single(m,a,r,q,pol,J,H):
    n=len(J)
    out=[];extra=[]
    signs=1-2*J
    for arm in SYSTEMS:
        B=pol[arm][:n].astype(bool)
        active=B&~H
        known=-int(signs[B&H].sum())
        s=int(signs[active].sum());d=int(active.sum())
        p=homogeneous(d,s,0,q/100)
        pbad=homogeneous(d,s)
        u=summary(d,s,known)
        # Positive and negative inverse propensity contrasts. The latter has a population
        # interpretation under independent tasks with failed inputs hidden, absent here.
        h=np.where(J==0,q/100,1-q/100)
        ipneg=(signs[active]/h[active]).sum()
        ippos=-(signs[B&H]/h[B&H]).sum()
        out.append(dict(m=m,a=a,r=r,q=q,arm=arm,n=n,approved=int(H.sum()),changed=int(B.sum()),d=d,known=known,
            sign=s,pp=p,unadjusted=pbad,gate=int(p<=.05),badgate=int(pbad<=.05),
            lower=u['l']if q==50 else '',upper=u['r']if q==50 else '',trainGate=int(known>0),
            ips_pos=ippos/n,ips_neg=ipneg/n))
    if q==50:
        for key,M in INTERACT.items():
            assert sum(M.values())==0
            c=sum(t*pol[o][:n]for o,t in M.items())
            g=int(c[~H]@signs[~H]);v=int(c[~H]@c[~H]);known=-int(c[H]@signs[H])
            extra.append(dict(m=m,a=a,r=r,q=q,contrast=key,n=n,residual=g,known=known,variance_bound=v,
                joint=g+known,halfwidth=math.sqrt(2*math.log(40)*v)))
    return out,extra
def compute():
    A=[];W=[]
    for m,a in SETTINGS:
        z=get(m,a)
        for r in REPS:
            for q in RATES:
                p,_=codes(m,a,r,q);J,H=feedback(m,a,r,q,z)
                rows,fx=single(m,a,r,q,p,J,H)
                A.extend(rows);W.extend(fx)
        print('estimated',m,a,len(A),flush=True)
    return A,W
def run():
    checks=allchecks()
    FINAL.mkdir(exist_ok=True)
    p=FINAL/'evidence.csv';h=FINAL/'effects.csv'
    assert not p.exists()and not h.exists()
    A,W=compute()
    csvfile(p,A);csvfile(h,W)
    print('estimates',len(A),len(W),write(FINAL/'evidence.json',
        dict(cells=checks,receipts=receipts(),tests=sha(p),interactions=sha(h),src=hashes())),flush=True)
if __name__=='__main__':run()

