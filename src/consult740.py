"""Construct a runtime policy from the agent's re-solved archive. Never read a development answer."""
import sqlite3,sys,os,collections,itertools,math,json
import serve739 as fitted
from serve739 import ROOT,Path,src,load,hx,sha,put
import grade712 as syntax
OUT=ROOT/'results/program/740'
MODES=('D','F','R','L','audit','age','reverse','global','archive','copy')
def label(p,g):
    # Compare against a retained past call. No development targets are accepted.
    op,stats=syntax.check(p,g)
    return int(stats['joint'])
def consult(i,archive,answers,review):
    # answers contains completions on the archive alone.
    positive=collections.Counter()
    per=collections.Counter()
    spend=collections.Counter()
    assert set(answers)=={x['key']for x in archive}and len(answers)==len(archive)
    for x in archive:
        ys=answers[x['key']]
        assert set(ys)=={'D','R'}
        rewards={v:label(ys[v],x)for v in ('D','R')}
        gain=rewards['R']-rewards['D']
        per[x['action']]+=gain
        for v,y in ys.items():
            positive[v]+=rewards[v]
            spend['inputs']+=y['inputs'];spend['outputs']+=y['outputs'];spend['checks']+=1
        review.append(dict(stage=i+1,key=x['key'],api=hx(x['action']),unpractised=int(x['at']>i),
                           D=rewards['D'],R=rewards['R'],gain=gain))
    assert len(per)*2==len(archive)and sum(per.values())==positive['R']-positive['D']
    return dict(net={hx(k):v for k,v in per.items()},global_gain=sum(per.values()),retained=len(archive),**spend)
def routes(i,j,summary,q):
    assert set(q)=={'q','key'}
    near=src.rank(j,q['q'])
    assert all(k['at']<=j and k['key']!=q['key'] for k in near)
    z=near[0];prediction=hx(z['action'])
    new=z['at']>i
    gain=summary['net'][prediction]
    age='R'if new else'D'
    modes=dict(D='D',F='F',R='R',L='L',copy='copy',age=age,reverse='D'if new else'R',
               audit='R'if gain>0 else'D'if gain<0 else age,
               archive='R'if gain>0 else'D',**{'global':'R'if summary['global_gain']>0 else'D'})
    assert set(modes)==set(MODES)
    return dict(modes=modes,api=prediction,demos=[x['key']for x in near],unpractised=int(new),gain=gain)
def decide(a,records):
    plan=[];review=[]
    assert len(records)==4
    for i,block in enumerate(records):
        j=min(i+1,3)
        archive=src.memory(j)
        keys={x['key']for x in archive}
        queries={q['key']:q for q in src.queries(i)if q['key']not in keys}
        assert set(block['routes'])==keys|set(queries)
        answers={k:{v:block['proposals'][block['routes'][k][v]]for v in ('D','R')}for k in keys}
        report=consult(i,archive,answers,review)
        choices={k:routes(i,j,report,x)for k,x in queries.items()}
        assert len(choices)==[400,592,800,800][i]
        plan.append(dict(controls=report,choices=choices))
    assert len(review)==324
    return dict(plan=plan,review=review)
def pins():
    ps=map(Path,[__file__,syntax.__file__,src.__file__,fitted.__file__,src.DOC])
    return {f.name:sha(f)for f in ps}
def path(a):return OUT/a.m/a.policy
def lock(a):
    records,z,check=fitted.access(a)
    sig=pins();decisions=decide(a,records)
    assert sig==pins()
    p=path(a)
    print('verified',a.m,a.policy,put(p/'locked.json',dict(job=os.environ['SLURM_JOB_ID'],model=a.m,policy=a.policy,
        training=z['job'],code=sig,verified=check,decisions=put(p/'choices.json',decisions))),flush=True)
def read(a):
    p=path(a);seal=load(p/'locked.json')
    records,z,check=fitted.access(a)
    assert seal['verified']==check and seal['training']==z['job']and seal['code']==pins()
    assert seal['model']==a.m and seal['policy']==a.policy
    assert sha(p/'choices.json')==seal['decisions']
    decisions=load(p/'choices.json')
    assert decisions==decide(a,records)
    return decisions,records,z,sha(p/'locked.json')
def mock(m):
    # Construct an archive-only model with a known pattern of successes. Sensor inputs exclude all probe completions.
    a=src.config(m,'0','B');records=[]
    for i in range(4):
        j=min(i+1,3)
        items=src.memory(j)
        msgs,links=src.questions(a,i)
        outs={}
        for n,x in enumerate(items):
            winner='R'if n%6<2 else'D'if n%6<4 else'none'
            for v in ('D','R'):
                outs[links[x['key']][v]]=dict(text=src.call(x)if v==winner else 'bad',stopped=True,special=False,inputs=1,outputs=2)
        records.append(dict(routes=links,proposals=outs))
    plans=decide(a,records)
    for i,b in enumerate(plans['plan']):
        assert b['controls']['checks']==[100,148,200,200][i]
        for t in b['choices'].values():
            r=t['modes']
            assert r['audit']==('D'if t['gain']<0 else'R'if t['gain']>0 else r['age'])
    assert sum(len(q['choices'])for q in plans['plan'])==2592
    print('mock: archive prompts only, observed 324 archive cases, 2592 decisions')
if __name__=='__main__':
    os.umask(0o077)
    mode,m,*arms=sys.argv[1:]
    if mode=='mock':mock(m)
    else:
        assert mode=='lock'
        for v in arms:lock(src.config(m,'0',v))
