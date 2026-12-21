"""Paired diagnostic intervals and selective task and formatting sensitivities after sealing."""
from trace499 import ROOT,sha,hx,put,os,sys,json,Path,collections
import csv,statistics
import numpy as np
BASE=ROOT/'results/program'
DEST=BASE/'514'
PLAN=ROOT/'notes/514_pre.md'
PAIRS={'500':'E10-C10 E1-S E10-S C10-S E10-E1','513':'B-R B-C R-C L-C B-L R-L',
       '503':'A-E A-B B-R R-E K-E E-S K-S B-S B-E'}
def read(p):return json.loads(p.read_text())
def sheet(p):
    with p.open()as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('x')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return sha(p)
def load(study,m,o):
    source=BASE/study/m/('order'+o)
    claim=read(source/'graded.json')
    assert claim['seal']==sha(source/'seal.json')
    for name,sig in claim['files'].items():assert sha(source/name)==sig
    sizes=(15,24)if study=='503'else(8,64);n,k=sizes
    rows=sheet(source/'items.csv')
    tasks=sheet(source/'tasks.csv');totals=sheet(source/'aggregate.csv')
    aggregate={v['policy']:v for v in totals}
    pos={v['task']:int(v['position'])for v in tasks}
    assert sorted(pos.values())==list(range(1,n+1))
    ts=sorted(pos)
    keyed={(r['policy'],r['task'],r['id'],int(r['stage'])):r for r in rows}
    assert len(keyed)==len(rows)
    ids={t:sorted(set(r['id']for r in rows if r['task']==t))for t in ts}
    assert all(len(v)==k for v in ids.values())
    old=np.array([pos[t]<n for t in ts])[:,None]
    def array(v,r):
        return np.array([[r(t,u)for u in ids[t]]for t in ts],dtype=np.float64)
    items={}
    for v,bill in aggregate.items():
        def get(f,s=n):
            return array(v,lambda t,u:float(keyed[v,t,u,pos[t]if s=='own'else s][f]))
        final=get('score');own=get('score','own')
        revise=get('strict') if study=='503'else get('strip')
        if study=='503':
            for i,t in enumerate(ts):
                if t not in ('task363','task1687','task875'):revise[i]=final[i]
        sem=old*n/(n-1)
        values=dict(final=final,old=final*sem,bwt=(final-own)*sem,immediate=own,
                    alternate=revise,out=get('out'),cap=get('cap'if study=='503'else'capped'))
        for name in ('final','old','bwt','immediate'):
            key='diagonal' if name=='immediate'and study!='503'else name
            assert abs(float(bill[key])-values[name].mean())<1e-9
        for row in tasks:
            if row['policy']!=v:continue
            t=row['task'];assert pos[t]==int(row['position'])
            assert abs(float(row['final'])-final[ts.index(t)].mean())<1e-10
        items[v]=values
    return items,ts,ids,sha(source/'graded.json')
def difference(x,y):
    a={q:x[q]-y[q]for q in x}
    z=x['cap']+2*y['cap']
    for j,k in enumerate(('short','left','right','both')):
        a['n_'+k]=(z==j).astype(np.float64)
        a['effect_'+k]=(z==j)*a['final']
    assert np.allclose(a['final'],sum(a['effect_'+k]for k in ('short','left','right','both')))
    return a
def summarize(study,m,orders):
    loadings=[load(study,m,o)for o in orders];panels=[a[0]for a in loadings]
    ts,ids=loadings[0][1:3]
    assert all(t==ts and u==ids for p,t,u,s in loadings)
    n=len(ts);k=len(ids[ts[0]]);N=10000
    rng=np.random.default_rng(10514)
    weights=rng.multinomial(k,np.ones(k)/k,(N,n)).reshape(N,-1)/(k*n)
    keep=[i for i,t in enumerate(ts)if t not in ('MeetingBank','Py150')]
    out=[];per=[];cuts=[];names=('final','old','bwt','immediate','alternate')
    for pair in PAIRS[study].split():
        v,w=pair.split('-')
        effects={o:difference(p[v],p[w])for o,p in zip(orders,panels)}
        effects['average']={q:(a+effects[orders[1]][q])/2 for q,a in effects[orders[0]].items()}
        for o,d in effects.items():
            base=dict(study=study,model=m,order=o,contrast=pair)
            draws=weights@np.stack([d[j].flatten()for j in names],axis=1)
            lo,hi=np.quantile(draws,[.025,.975],axis=0)
            vals=d['final'].mean(axis=1)
            drop=(vals.sum()-vals)/(n-1)
            for j,name in enumerate(names):
                out.append(dict(**base,endpoint=name,mean=d[name].mean(),lo=lo[j],hi=hi[j]))
            for i,t in enumerate(ts):
                per.append(dict(**base,task=t,final=vals[i],alternate=d['alternate'][i].mean(),
                      delta_out=d['out'][i].mean(),delta_cap=d['cap'][i].mean(),drop=drop[i],
                      both_short=d['n_short'][i].mean(),effect_short=d['effect_short'][i].mean()))
            cuts.append(dict(**base,mean=vals.mean(),low_drop=min(drop),high_drop=max(drop),positive=int(sum(vals>1.e-10)),
                negative=int(sum(vals< -1.e-10)),alt=d['alternate'].mean(),out=d['out'].mean(),cap=d['cap'].mean(),
                omit_code_summary=d['final'][keep].mean()if study!='503'else '',
                **{q:val.mean() for q,val in d.items()if q.startswith(('n_','effect_'))}))
            if o=='average':
                print(pair,*(round(100*x,2)for x in (vals.mean(),lo[0],hi[0],min(drop),max(drop),d['effect_short'].mean(),d['final'][keep].mean())))
    dest=DEST/study/m;dest.mkdir(exist_ok=False,parents=True)
    files={name:write(dest/name,rows)for name,rows in [('intervals.csv',out),('tasks.csv',per),('sensitivity.csv',cuts)]}
    print(put(dest/'audit.json',dict(files=files,ids=hx(ids),source={o:x[3]for o,x in zip(orders,loadings)},
              seed=10514,draws=N,pins={f.name:sha(f)for f in [Path(__file__),PLAN]},job=os.environ['SLURM_JOB_ID'])))
if __name__=='__main__':
    os.umask(0o077);q,m=sys.argv[1:]
    assert q in PAIRS
    summarize(q,m,['7','8']if q=='503'else ['1','2'])
