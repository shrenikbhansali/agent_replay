"""Fresh assignment replication on an established inventory. Keep pending outcomes out of routing."""
from bridge452 import reader,history,Yparts,features,STORE,private,secrets
from assess455 import *
from grade437 import pwrite
import statistics
Z=192
TRIAL=STORE.parent/'replication455'
FILE=TRIAL/'key.json'
HIST=TRIAL/'pilot.json'
OUT=BASE.parent/'replication455'
CHOICE=OUT/'policies.json'
STAMP=OUT/'stamp.json'
def sources():
    return dict(reference=private(),procedure=files(),pre=sha(ROOT/'notes'/'455_repetition_pre.md'),
            routine={k:sha(ROOT/'src'/(k+'.py'))for k in ('observed453','assess455','repeat455')})
def experiments(F,dry):
    if dry:
        gen=np.random.default_rng(455)
        return gen.integers(0,3,size=(3,F.n)),gen.integers(0,2,size=(len(F.ids),2))
    if not FILE.exists():
        gen=np.random.default_rng(secrets.randbits(128))
        write(FILE,dict(order=F.ids,code=sources(),assignment=gen.integers(0,3,size=(Z,F.n)).tolist()))
    q=read(FILE)
    assert q['code']==sources()and q['order']==F.ids
    J=np.array(q['assignment'],int)
    assert J.shape==(Z,F.n)and np.isin(J,[0,1,2]).all()
    Y,C=Yparts(F)
    return J,Y
def release(F,dry=False):
    J,Y=experiments(F,dry);pilots=[]
    for j in J:
        a,b=history(Y,j)
        pilots.append([a.tolist(),b.tolist()])
    return pilots
def plans(F,pilots):
    D=max(x[0].count(-1)for x in pilots)
    values=levels(D,W,[FIVE,HALF,FIVE/Z]);choices=[]
    for r,(a,b)in enumerate(pilots):
        x=commitments(F,r,np.array(a),np.array(b),reader,values)
        choices.append(x)
        if (r+1)%12==0 or len(pilots)<12:print('plan',r,ghash(repr(x)),flush=True)
    return choices,values
def enroll():
    assert not STAMP.exists()and not CHOICE.exists()
    F=features()
    pilots=release(F)
    doc=write(HIST,dict(pilots=pilots,source=sha(FILE)))
    result,_=plans(F,pilots)
    q=write(CHOICE,dict(records=result,release=doc))
    print('locked',write(STAMP,dict(code=sources(),marks=sha(FILE),pilot=doc,choices=q)),flush=True)
def plain(rows):
    T={}
    for k in sorted(set(q['trial']for q in rows)):
        r=[v for v in rows if v['trial']==k]
        assert [v['draw']for v in r]==list(range(len(r)))
        t={l:float(np.mean([x[l]for x in r]))if r[0][l]!=''else ''for l in r[0]if l not in ('draw','trial')}
        t['se']=float(np.std([x['gain']for x in r],ddof=1)/np.sqrt(len(r)))
        T[k]=dict(trial=k,**t)
        print('results',k,*(round(t[f],4)if t[f]!=''else '.'for f in
               ('gain','se','approve','wrong','covers','positive_net','family')),flush=True)
    return list(T.values())
def comparisons(rows):
    U={k:np.array([v['gain']for v in rows if v['trial']==k])for k in sorted(set(q['trial']for q in rows))}
    a='adaptive_count_gate';out=[]
    for b,z in U.items():
        d=U[a]-z
        out.append(dict(A=a,B=b,mean=float(d.mean()),se=float(d.std(ddof=1)/np.sqrt(len(d))),
             better=int(sum(d>0)),worse=int(sum(d<0)),tied=int(sum(d==0))))
    return out
def outcome(F,J,Y,c,tbl):
    rows=[]
    for r,(j,x)in enumerate(zip(J,c,strict=True)):
        for mode,P in x['policies'].items():
            for key in P:
                row,_=calc(F,Y,j,x,mode,key,tbl,r)
                rows.append(row)
    return rows,plain(rows),comparisons(rows)
def grade():
    assert read(STAMP)==dict(code=sources(),marks=sha(FILE),pilot=sha(HIST),choices=sha(CHOICE))
    H=read(HIST);A=read(CHOICE)
    assert H['source']==sha(FILE) and A['release']==sha(HIST)
    F=features()
    c,tbl=plans(F,H['pilots'])
    assert A['records']==c
    J,Y=experiments(F,False)
    assert release(F)==H['pilots']
    rows,sums,diff=outcome(F,J,Y,c,tbl)
    sig={k:pwrite(OUT/(k+'.csv'),data)for k,data in [('record',rows),('summary',sums),('paired',diff)]}
    print('report',write(OUT/'result.json',dict(verification=sha(STAMP),tables=sig)),flush=True)
def mock():
    F=features();J,Y=experiments(F,True);H=release(F,True)
    c,t=plans(F,H)
    assert c==plans(F,H)[0]
    rows,agg,paired=outcome(F,J,Y,c,t)
    assert len(rows)==len(J)*len(agg)and len(paired)==len(agg)
    print('dry',len(rows),len(agg))
if __name__=='__main__':
    os.umask(0o077)
    {'dry':mock,'enroll':enroll,'grade':grade}[sys.argv[1]]()
