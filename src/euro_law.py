"""Census risks for the prospective comparisons in note 115."""
import math
import sys
from collections import defaultdict
from functools import lru_cache
from fractions import Fraction
import numpy as np
import stats_io as io
from euro import *
import point_law as pl
import point_report as pr
import plug
import balanced_risk as br
from fifty_risk import hyper

AUX=('regularized','cautious','sparse')
OTHERS=('uniform','groups','previous','mixed','mixed_base')
ALL=RULES+AUX+OTHERS

def setting(k):
    if k not in AUX:raise ValueError(k)
    return 47500 if k=='sparse' else N//3

def reserve(k,c):
    c=int(c)
    r=setting(k)
    if not 0<=c<=r:raise ValueError(c)
    if k=='sparse':
        return min(1250,2+N*c//(r+2*c)+math.isqrt(c)//2)
    a=c+1 if k=='regularized'else c+7+math.isqrt(4*c)
    return min((N-r)//2,N*a//(r+2*a))

@lru_cache(maxsize=256)
def aux(k,m):
    r=setting(k)
    acc=np.zeros(7,np.longdouble)
    for c,p in zip(*hyper(N,m,r)):
        if p<1.e-24:continue
        J=reserve(k,c)
        s=N-2*J
        assert r<=s<N and J>0
        z,w=hyper(N-r,m-c,2*J)
        C=m-z
        j=np.minimum(C,J)
        q=C.astype(float)*N/s
        H=q*q*(m-j)/(np.maximum(j,1)*max(1,m-1))
        for i,v in enumerate([1.,q-m,(q-m)**2,H,s+2*j,j,s]):
            acc[i]+=(p*w*v).sum()
    assert abs(acc[0]-1)<1.e-11
    d=dict(zip('mass bias Q H cost profiles screen'.split(),(acc/acc[0]).astype(float)))
    assert d['cost']<=N+1e-7
    return dict(**d,m=m,cross=0,D2=0)


@lru_cache(maxsize=256)
def refit(m):
    """Recompute reference risks from suffix count recurrences.

    At prefix length s the probability mass is the suffix count law for
    the required number of residual hits. A positive remaining budget
    additionally requires that the next grade be an error. Use the two
    unbiased identities in the paper to avoid tiny squared differences.
    """
    if not m:return pl.quota(0).copy()
    stats=[]
    for c in range(min(m,N//3)+1):
        for r in range(3):
            a=2*c+r
            if not a or N-a<c or a<m-c or (r and c==m):continue
            values,probs=hyper(N,m,a)
            h=m-c-int(values[0])
            if h<0 or h>=len(probs):continue
            weight=probs[h]*((m-c)/a if r else 1.)
            if not weight:continue
            s=N-a
            q=N*c/s
            stats.append((weight,a*q/s,a*q*(1-q/N)/(s-1),s+2*c+int(r>0),c,s+int(r>0)))
    z=np.array(stats,dtype=np.longdouble)
    p=z[:,0]
    assert abs(np.sum(p)-1)<1.e-11
    P,Q,cost,j,s=(p/p.sum())@z[:,1:]
    H=(m*P-Q)/(m-1) if m>1 else 0
    v=pl.quota(m).copy()
    for k,expected in [('Q',Q),('P',P),('H',H),('cost',cost),('verified',j),('screen',s)]:
        assert abs(expected-v[k])<=max(1e-11,1.e-8*abs(expected)),(m,k,expected,v[k])
        v[k]=float(expected)
    return v


def law(m,proof=None):
    if proof is None:primary={'stopped':pl.four(m),'quota':pl.quota(m)}
    else:primary=pr.verify(m,pl.all_rules(m),proof)
    primary['dense']=plug.moments(m)
    primary['balanced']=br.moments(m)
    ref=primary['quota']=refit(m)
    for val in ['Q','H']:
        assert primary['balanced'][val]<=2.935*ref[val]+1e-7
    primary.update({k:aux(k,m)for k in AUX})
    return primary

def table(sid,b):
    board=load(RESULT)
    assert board['commit']==digest(COMMIT)and load(COMMIT)['launch']==digest(LAUNCH)
    return restore(BASE/'tables.npz',board['views'])[f'{sid}_{b}']

def duplicates(d,xy):
    # Identical token IDs with a fixed common width, length and reference.
    # Compute an oracle check using all measured bits and a separate key map.
    indices={}
    rep=[]
    for i,l in enumerate(d['length']):
        k=(d['x'][i,:l].tobytes(),int(d['key'][i]))
        rep.append(indices.setdefault(k,i))
    rep=np.array(rep)
    pos=np.array(list(indices.values()))
    different=xy!=xy[:,rep]
    groups=len(indices)
    errors=int(xy[0,pos].sum())
    cost=groups+2*errors
    valid=not different.any()
    return dict(groups=groups,distinct_errors=errors,disagreement=int(different.sum()),
                cost_if_complete=cost,fits=int(cost<=N),exact=int(cost<=N and valid))


def measure(sid):
    rec=[];memo=[];proof=pr.proofs()
    fixed=io.csv_rows(REPORT/'cases.csv')
    for band in range(4):
        head=ident(sid,band)
        xy=table(sid,band)
        y=xy[0];m=int(y.sum())
        x1,x2=xy[1:]
        t=[int(np.sum(y&~x))for x in (x1,x2)]
        match=[r for r in fixed if int(r['sid'])==sid and int(r['band'])==band]
        assert len(match)==2 and [int(r['t'])for r in match]==t
        assert all(int(r['m'])==m for r in match)
        both=int(np.sum(y&~x1&~x2))
        extra=duplicates(data(sid,band),xy)
        memo.append(dict(**head,m=m,t1=t[0],t2=t[1],both=both,**extra))
        key=law(m,proof)
        ref=key['quota']
        for metric,v,v2 in [('t1',t[0],None),('t2',t[1],None),('diff',t[0]-t[1],sum(t)-2*both),('total',m,None)]:
            refvar=pl.raw(ref,v,v2)
            for k in ALL:
                a=key[k]
                # As in 107, use imputation on the primary binary queries only.
                # In a difference both corrections cancel. The hit count is q.
                moment=key['mixed_base'] if k=='mixed' and metric in ('diff','total') else a
                risk=pl.raw(moment,v,v2)
                if refvar==0 and k!='mixed':assert risk<1e-10,(m,v,v2,k,risk)
                if k=='stopped':assert risk<=refvar*1.048046+1e-7
                if k=='balanced':assert risk<=refvar*2.935+1e-7
                rec.append(dict(**head,m=m,t1=t[0],t2=t[1],both=both,metric=metric,value=v,method=k,
                           mse=risk,quota=refvar,rmse=math.sqrt(risk),pp=math.sqrt(risk)/500,
                           ratio=math.sqrt(risk/refvar) if refvar else '',
                           bias=a['bias']*v/max(m,1),Q=a['Q'],H=a['H'],cost=a['cost'],
                           verified=a.get('profiles',a.get('verified',''))))
        print(head,'current mistakes',m,'regressions',t,'complete memo cost',extra['cost_if_complete'],flush=True)
    assert len(rec)==4*4*len(ALL)
    io.write(f'euro/risks_{sid}.csv',rec);io.write(f'euro/duplicates_{sid}.csv',memo)


def collect():
    panel=[r for s in range(6)for r in io.csv_rows(REPORT/f'risks_{s}.csv')]
    memo=[r for s in range(6)for r in io.csv_rows(REPORT/f'duplicates_{s}.csv')]
    assert len(panel)==24*4*len(ALL) and len(memo)==24
    io.write('euro/risks.csv',panel);io.write('euro/duplicates.csv',memo)
    rows=[];store={}
    for task in (*TASKS,'all'):
        n=6 if task!='all' else 24
        js=[x for x in panel if x['task']==task or task=='all']
        def pool(sub,key='mse'):
            means=[]
            for metric in ('t1','t2','diff','total'):
                a=[float(v[key]) for v in sub if v['metric']==metric]
                assert len(a)==n
                means.append(np.sqrt(np.mean(a)))
            return np.array(means)
        denom=pool([r for r in js if r['method']=='quota'])
        print('panel',task,'denominator',denom)
        reference=max(denom[:2])
        for k in ALL:
            sub=[x for x in js if x['method']==k]
            vals=pool(sub)
            use=max(vals[:2])
            ratio=use/reference if reference else ''
            case=dict(task=task,method=k,n=n,side1=vals[0],side2=vals[1],diff=vals[2],total=vals[3],worst=use,
                      quota=reference,ratio=ratio,pp=use/500,excess=use-reference,
                      diff_ratio=vals[2]/denom[2] if denom[2] else '',total_ratio=vals[3]/denom[3] if denom[3] else '',
                      cost=np.mean([float(v['cost'])for v in sub]))
            rows.append(case);store[(task,k)]=case
            if k in RULES+AUX:print(k,round(use,6),round(ratio,5) if reference else None)
    io.write('euro/summary.csv',rows)
    main=store[('10-19','dense')]
    a=main['ratio'];b=store[('10-19','balanced')]['ratio']
    print('primary',a,b,'dense >= 3',bool(a and a>=3),'balanced <=1.50',bool(b and b<=1.5))
    near=sum(1<=int(r['m'])<=20 and int(r['t1'])+int(r['t2'])>0 for r in memo)
    print('nonzero rare',near)
    counts=[sum(int(v['m'])for v in memo if v['task']==k)for k in TASKS]
    print('band errors',counts,'fivefold',counts[0]>0 and counts[0]>=5*counts[-1])
    print('would achieve exact recovery by memoization',[sum(int(v['exact'])for v in memo if v['task']==k)for k in TASKS])
    control=[z for z in io.csv_rows(REPORT/'checks.csv')]
    print('rechecks',sum(int(r['n'])for r in control),'changes',sum(int(r['changes'])for r in control))
    for label in ('cases','arms'):
        allrows=io.csv_rows(REPORT/f'{label}.csv')
        if label=='cases':
            for k in ('marginal','joint','total'):
                print(k,sum(int(r[k])for r in allrows),'of',len(allrows))
            continue
        for k in RULES:
            q=[r for r in allrows if r['method']==k]
            err=np.array([[float(r[v])for v in ['err1','err2']]for r in q])
            print('one draw',k,'cost',sum(int(r['cost'])for r in q),'MAE',np.abs(err).mean(),'RMSE',np.sqrt((err**2).mean()))


def xnli():
    known=io.csv_rows(io.RES/'point/fresh_law.csv')
    out=[]
    for p in known:
        if p['method']!='quota':continue
        for method in AUX:
            m=int(p['m']);t=int(p['t']);ref=float(p['mse'])*N**2
            v=aux(method,m);q=pl.raw(v,t)
            out.append(dict(dataset=p['dataset'],source=p['source'],side=p['side'],m=m,t=t,method=method,
                     risk=q,quota=ref,ratio=np.sqrt(q/ref)))
    io.write('euro/xn_controls.csv',out)
    for (task,method),r in io.group(out,['dataset','method']).items():
        def pool(k):
            return max(np.sqrt(np.mean([a[k]for a in r if a['side']==z]))for z in ['1','2'])
        print('XNLI',task,method,round(pool('risk')/pool('quota'),5))

if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    elif sys.argv[1]=='xnli':xnli()
    else:measure(int(sys.argv[1]))

