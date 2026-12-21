"""Sensitivity for 452. Evaluate failure-count boundaries without using pending results to select them."""
from judge452 import *
from observed453 import levels,small,best
from collections import Counter
HERE=BASE/'charges'
L=8
def build(t):
    h=read(ROLL)
    assert sha(ROLL)==read(HASH)['choices']and sha(HASH)==t['inputs']
    trials=h['data'];D=max(len(k['fixed']['trace']['ids'])for k in trials)
    charges=levels(D,L,[FIVE,FAM])
    rows=[]
    for r,o in enumerate(trials):
        for mode in ('fixed','adaptive','fail'):
            a=o[mode]['trace'];m=np.array(a['v'],int);z=(m==0).astype(int)-(m==1).astype(int)
            b,c=map(int,charges[len(z)])
            j=best(z,L,b);k=best(z,L,c)
            rows.append(dict(r=r,policy=mode+'_curve',**j,crit=b,secondary=k['change'],upper=-1))
            if mode=='fixed':
                ix=np.array(a['sign'],bool);d=int(ix.sum());v=z[ix]
                f=int(abs(v).sum());s=int(v.sum())
                for flag in ('ordinary','observed'):
                    if flag=='ordinary':n=d;charge=threshold(n)-1;w=threshold(n,FAM)-1
                    else:n,charge=small(d,f);_,w=small(d,f,FAM,FAM/10)
                    rows.append(dict(r=r,policy='positive_'+flag,d=d,k=d,s=s,f=f,lower=s-charge,
                               change=d if s>charge else 0,crit=charge,secondary=d if s>w else 0,upper=n))
    return rows
def run():
    t=read(CHECK);HERE.mkdir(exist_ok=True)
    data=build(t)
    h=write(HERE/'predictions.json',dict(code=sha(ROOT/'src'/'observed453.py'),source=sha(CHECK),choices=data))
    print('calibrations',h,flush=True)
    F=features();J=data452(F);Y,C=Yparts(F)
    sol=read(ROLL)['data']
    out=[];w=defaultdict(list)
    Q=Y[:F.n]
    for q in data:
        r=q['r'];a=q['policy'].split('_')[0];v=sol[r]['fixed'if a=='positive'else a]['trace']
        ids=np.array(v['ids'],int)
        use=ids[np.array(v['sign'],bool)]if a=='positive'else ids[:q['k']]
        j=J[r];hold=j==2
        s=int((j[use]==0).sum()-(j[use]==1).sum())
        f=int(sum(j[use]!=2))
        assert s==q['s']and f==q['f']and len(use)==q['k']
        direct=(Q[:,1]-Q[:,0])
        pilot=int(direct[j==1].sum())
        g=int(sum(direct[use]*hold[use]))
        switched=g if q['change']else 0
        res=dict(**q,pilot=pilot,gain=g,adopted=switched,net=pilot+switched,wrong=int(q['change']>0 and g<=0),
              valid=int(g>=q['lower']),agree=int(q['change']>0),family=int(q['secondary']>0))
        w[q['policy']].append(res);out.append(res)
    summ=[]
    for k,rec in w.items():
        z={a:float(np.mean([u[a]for u in rec]))for a in rec[0]if a not in ('policy','r')}
        summ.append(dict(policy=k,**z))
        print(k,*(round(z[j],3)for j in ('d','f','s','lower','gain','adopted','net','agree','family','valid','wrong')),flush=True)
    sig={k:pwrite(HERE/(k+'.csv'),z)for k,z in [('trials',out),('summary',summ)]}
    print('power',write(HERE/'report.json',dict(inputs=h,code=sha(ROOT/'src'/'power453.py'),out=sig)),flush=True)
if __name__=='__main__':
    from bridge452 import data as data452
    os.umask(0o077);run()
