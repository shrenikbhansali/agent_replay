"""382. Analytic counterfactual logging only. No training record is written from these labels."""
from querybasis import ROOT,HOME,read,write,sha,raw
from queryoracle import lookup
from rep373 import OUT as REPS
from classpanel import reduce_panel,as_labels,serve
from querystats import csvfile
import numpy as np,csv,sys,collections
OUT=HOME/'teaching381'
def panel(s,kind):
    if kind in ('DGE','DGER'):
        v,x,o=raw(s,4);t,f=lookup(s,4)
        cols=[1,0,3,2][:len(kind)]
        for u in v['stream']:
            y=np.array([int(t[u]is not None and z is not None and z[t[u][0]]==t[u][1])for z in f[u]])
            yield u,v['work'][u]['db'],np.asarray(o[u]['group'])[:,cols],y[cols]
    else:
        v,choices=kind.split('_')
        d=REPS/f'panels_{s}_3731'
        z=read(d/'scores.json')
        assert all(sha(d/n)==h for n,h in z['files'].items())
        pub=read(d/'public.json')
        names=[v+'.'+g for g in choices]
        cols=[pub['keys'].index(k)for k in names]
        with open(d/'cases.csv')as f:
            for r in csv.DictReader(f):
                u=r['uid']
                yield u,r['db'],np.asarray(pub['obs'][u]['eq'])[:,cols],np.array([int(r[k])for k in names])
def one(eq,y):
    g=reduce_panel(eq)
    x=as_labels(g,y);v=int(x.sum())
    j=int(x.argmax())if v else -1
    n=len(g.groups[j])if v else 0
    counts=[len(c)for c in g.groups]
    r=dict(covered=v,raw=int(y.max()),lost=int(y.max()-v),classes=g.m,valid=g.raw_valid,ambiguous=int(g.ambiguous>0),
        dropped=g.discarded,one=int(n==1),two=int(n==2),multi=int(n>1),all=int(n==g.k),width=n,
        missed=int(j>0),direct_missed=int(v and g.slot[0]!=j),no_direct=int(v and y[0]==0))
    success=dict(always=float(j==0),proposal=n/max(1,sum(counts)),unique=v/max(1,g.m))
    for frac in (0.25,0.5,0.75,1.0):
        a=frac/g.k;p=serve(g,a)
        val=float(p@x);key=str(int(frac*100))
        success['serve'+key]=val
        success['balance'+key]=val
        r['review'+key]=p[0]if g.m else 0.
    keep=success.copy()
    for k in keep:
        if k.startswith('balance'):
            a=int(k[7:])/100/g.k
            prior=serve(g,a)
            keep[k]=success[k]*a/prior[j]if v else 0.
            assert abs(keep[k]-a*v)<1.e-10
    return r,success,keep
def summary(s,kind):
    records=[(u,d,*one(g,y))for u,d,g,y in panel(s,kind)]
    assert len(records)==(5747 if '_'not in kind else 1244)
    assert len(set(a[0]for a in records))==len(records)
    _,db,a,b,c=zip(*records)
    db=np.array(db)
    tab=lambda a: {k:np.array([r[k]for r in a])for k in a[0]}
    a,b,c=map(tab,(a,b,c))
    summary=dict(size=s,panel=kind,tasks=len(db),dbs=len(set(db)),**{k:float(v.sum())for k,v in a.items()})
    out=[]
    def freq(p):
        bins=np.unique(db,return_inverse=True)[1]
        return np.bincount(bins,weights=p)/p.sum()
    v=a['covered']
    for key,q in b.items():
        w=c[key]
        share={k:float(w@a[k]/w.sum())for k in ['one','multi','width','two','all','missed','direct_missed','no_direct','classes','valid']}
        tv=float(abs(freq(v)-freq(w)).sum()*.5)
        tv_ex=float(abs(w/w.sum()-v/v.sum()).sum()*.5)
        if key.startswith('balance'):assert tv_ex<1.e-10 and tv<1.e-10
        out.append(dict(size=s,panel=kind,law=key,committed=float(q.sum()),service=float(q.mean()),records=float(w.sum()),
            review=float(a['review'+key[7:]].sum())if key.startswith('balance')else'',db_tv=tv,example_tv=tv_ex,**share))
    return summary,out
def run():
    OUT.mkdir(exist_ok=True)
    d=OUT/'diagnostic382';d.mkdir(exist_ok=True)
    assert not (d/'check.json').exists()
    stats=[];laws=[]
    for s in '17':
        for kind in ['DGE','DGER','D_DGM','M_DGM','D_DMX','M_DMX']:
            a,b=summary(s,kind)
            stats.append(a);laws.extend(b)
            print('panel',s,kind,*[a[k]for k in ('tasks','raw','covered','one','missed','ambiguous','lost')],flush=True)
            if kind=='DGE':
                for row in b:
                    print('law',s,row['law'],*[round(row[k],4)for k in ('service','records','one','missed','no_direct','db_tv','example_tv')])
    csvfile(d/'observations.csv',stats);csvfile(d/'policies.csv',laws)
    print('frozen',write(d/'check.json',dict(files={p.name:sha(p)for p in d.glob('*.csv')},
       code={p:sha(ROOT/'src'/(p+'.py'))for p in ('classpanel','archdiag','queryoracle','judgment')})))
if __name__=='__main__':run()
