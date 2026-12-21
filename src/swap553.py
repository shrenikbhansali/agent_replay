"""Refit only on older observations. Cross every decision list with all the frozen response profiles."""
import sqlite3,sys,os,math,time,collections
import govern553 as learn
from govern553 import ROOT,sha,hx,c,load,Path,put,OUT,SHAPE,NOTE
from value551 import marked,write
def states(m,v,draw):
    data,proof=marked(m,v,draw)
    dest=ROOT/'results/program/550'/m/(v+draw)
    speed=load(dest/'speed.json')
    assert speed['source']==proof and speed['pins']['fast550.py']==sha(ROOT/'src/fast550.py')
    return data,sha(dest/'speed.json')
def baselines(plain,enhanced,n):
    return {'H':c.programs(plain,n),'L':c.programs(enhanced,n)}
def controllers(data,known):
    # Every call to controllers is given a strict prefix.
    n=max(x['i']for x in data)+1
    assert min(x['i']for x in data)==0 and {x['i']for x in data}==set(range(n))
    plain=learn.seq(data,False);allcases=learn.seq(data)
    programs=baselines(plain,allcases,n)
    for use,cases in [(True,allcases),(False,plain)]:
        table=learn.packed(cases,n)
        if use:programs['Q']=learn.fit(table,0)
        for actor,correct in known.items():
            assert len(correct)==len(cases)
            w=learn.maskof(cases,correct)
            for name,bonus in ([('fit',.03),('zero',0)]if use else[('plain',.03)]):
                out=learn.fit(table,w,bonus)
                learn.verify_fit(out,data,correct)
                programs[name+actor]=out
    return programs
def predict(programs,sample):
    act={key:learn.act(p,sample)for key,p in programs.items()}
    act['S']=act['H']or sample['sel'].get('case/both/8')
    return act
def measure(test,actions,marks):
    counts=collections.Counter(n=len(test),games=len({x['i']for x in test}))
    anyloss=set();anyw=set()
    for x,p,w in zip(test,actions,marks):
        h=p is not None;right=x['target']==p if h else bool(w)
        counts.update(dict(actor=w,covered=int(h),auto_match=int(h and right),
                   gain=int(right and not w),loss=int(w and not right),
                   net=int(right)-w,match=int(right)))
        if not w:anyw.add(x['i'])
        if not right:anyloss.add(x['i'])
    counts['traces']=counts['games']-len(anyloss)
    counts['traces_actor']=counts['games']-len(anyw)
    assert counts['match']==counts['actor']+counts['gain']-counts['loss']==counts['actor']+counts['net']
    return counts
def run(m,draw,arms):
    start=time.monotonic();assert arms in ('UR','URAF')
    profiles={};sources={}
    for a in arms:profiles[a],sources[a]=states(m,a,draw)
    rows=[];effects=[];lists={};bydomain=[];roll=[];swaps=[]
    for d in SHAPE:
        x=learn.fetch(d);actor={};ids=[w['id']for w in x];lists[d]={}
        for a,table in profiles.items():
            assert [k['id']for k in table[d]]==ids
            actor[a]=[w['correct']for w in table[d]]
        totals=collections.defaultdict(collections.Counter)
        total=0
        for stage in range(2,7):
            old=[z for z in x if z['stage']<stage];end=len(old)
            test=[z for z in x if z['stage']==stage];n=len(test)
            assert old==x[:end]and test==x[end:end+n]and n>0
            fitted=controllers(old,{k:ok[:end]for k,ok in actor.items()})
            lists[d][stage]=fitted
            chosen=[predict(fitted,z)for z in test];total+=n
            for name in chosen[0]:
                actions=[p[name]for p in chosen]
                for a,ok in actor.items():
                    summary=measure(test,actions,ok[end:end+n])
                    totals[name,a].update(summary)
                    rows.append(dict(domain=d,boundary=stage,policy=name,reader=a,rules=len(fitted['H'if name=='S'else name]),**summary))
            x1=[p['fitU']for p in chosen];x2=[p['fitR']for p in chosen]
            swaps.append(dict(domain=d,stage=stage,n=n,different=sum(a!=b for a,b in zip(x1,x2)),
                 unique_u=sum(a is not None and b is None for a,b in zip(x1,x2)),
                 unique_r=sum(a is None and b is not None for a,b in zip(x1,x2))))
            print('stage',d,stage,end,n,len(fitted['fitU']),len(fitted['fitR']),round(time.monotonic()-start,1),flush=True)
        for (policy,a),r in totals.items():
            assert r['n']==total
            roll.append(dict(domain=d,policy=policy,reader=a,delta=r['net']/total,call_saving=r['covered']/total,
                     accuracy=r['match']/total,**r))
        for method in ('fit','zero','plain'):
            for ref in ('swap','S','Q','L','H','direct'):
                inc=[]
                for a,b in ('UR','RU'):
                    own=totals[method+a,a];key=method+b if ref=='swap'else ref
                    baseline=own['actor']if key=='direct'else totals[key,a]['match']
                    inc.append((own['match']-baseline)/total)
                effect=sum(inc)/2
                effects.append(dict(domain=d,policy=method,against=ref,n=total,u=inc[0],r=inc[1],mean=effect))
                if method=='fit':print(d,ref,*(round(z*100,3)for z in [*inc,effect]),flush=True)
        bydomain.append(total)
    for method in ('fit','zero','plain'):
        for ref in ('swap','S','Q','L','H','direct'):
            r=[x for x in effects if x['policy']==method and x['against']==ref]
            assert len(r)==3
            item=dict(domain='mean',policy=method,against=ref,n=sum(bydomain),
                      **{k:sum(q[k]for q in r)/3 for k in ('u','r','mean')})
            effects.append(item)
            if method=='fit':print('mean',ref,*(round(item[k]*100,3)for k in ('u','r','mean')),flush=True)
    p=OUT/m/('bank'+draw)/arms;p.mkdir(parents=True,exist_ok=False)
    saved={k:write(p/(k+'.csv'),table)for k,table in dict(stages=rows,summary=roll,effects=effects,changes=swaps).items()}
    code={f.name:sha(f)for f in (Path(__file__),ROOT/'src/govern553.py',ROOT/'src/value551.py',ROOT/'src/audit514.py',NOTE)}
    print('done',put(p/'checked.json',dict(programs=put(p/'policies.json',lists),sha=code,claims=sources,
           evidence=sha(OUT/'audit.json'),tables=saved,job=os.environ['SLURM_JOB_ID'],seconds=time.monotonic()-start)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
