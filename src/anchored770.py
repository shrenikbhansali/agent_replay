"""Effects of changing the first or last four tools on other, fixed-position tools."""
import sqlite3,os,sys,csv,itertools,collections,numpy as np
from pathlib import Path
import refit769 as fitted
from refit769 import ROOT,Path,hx,sha,put,load,src
import grade712 as grade
from grade712 import write
data=src.data
OUT=ROOT/'results/program/770'
METRICS=('joint','method','arguments','valid','declared','moved','guard','copy','stopped','inputs','outputs')
def table(m,draws,kinds):
    proof={};common={};rows=[];fees=[]
    assert load(data.LOCK)['pins']==data.pins()
    for i,draw in enumerate(draws):
        for kind in kinds:
            for v in src.CELLS:
                assert (fitted.dest(src.config(m,kind+draw,v))/'checked.json').exists()
    # Scoring labels are opened only after every requested treatment, assignment and control is sealed.
    target={x['key']:x for x in data.fetch('reference')}
    api={k:hx(x['action'])for k,x in target.items()}
    # The enrollment manifest escapes Unicode during serialization. Training IDs retain UTF-8.
    # Require a one-to-one map and verify both count representations against the locked manifest.
    enrollment={hx(x['action']):data.hx(x['action'])for x in target.values()}
    assert len(enrollment)==len(set(enrollment.values()))==50
    assert len(target)==1169 and {enrollment[k]:n for k,n in collections.Counter(api.values()).items()}==load(data.LOCK)['counts']
    assert set(enrollment)=={hx(k)for k in src.old.state(3)[0]}
    moved,guard=src.control()
    pairs=src.assignments('X1')
    known={src.old.call(r)for r in src.old.state(3)[1]};names=src.old.state(3)[0]
    grade.test()
    for draw,kind,v in itertools.product(draws,kinds,src.CELLS):
        setting=kind+draw
        a=src.config(m,setting,v)
        records,s,ref=fitted.access(a)
        proof[setting+v]=ref
        sig=src.assignments(v)if v in src.train.PAIRED else {}
        assert bool(sig)==(v!='B')
        assert not any(z['routes']or z['proposals']for z in records[:-1])
        for i,result in enumerate(s['bills']):
            b=result['train']
            assert common.setdefault((v,kind,i),b)==b
            mark={k:b[k]for k in ('old','new','n','steps','fresh_display','earlier_display','multiset','labels','order','history','outputs')}
            assert common.setdefault(('both',i),mark)==mark
            assert common.setdefault(('tokens',kind,i),b['inputs'])==b['inputs']
            fees.append(dict(m=m,seed=a.seed,kind=kind,job=s['job'],**b))
        x=records[-1]
        assert set(x['routes'])==set(target)
        for k,t in target.items():
            action=api[k];q=pairs.get(action);g=q['pair']if q else -1
            if q:assert q['stage']==t['at']
            sign=sig.get(action,{}).get('sign',0)
            assert (sign==0)==(g<0 or v=='B')
            for view,h in x['routes'][k].items():
                y=x['proposals'][h]
                focus=1 if view=='full'else -1
                assert common.setdefault(('tokens',k),y['inputs'])==y['inputs']
                assert common.setdefault((kind,k,focus),y['digest'])==y['digest']
                op,stats=grade.check(y,t)
                rows.append(dict(m=m,draw=draw,seed=a.seed,kind=kind,arm=v,key=k,api=action,at=t['at'],pair=g,sign=sign,focus=focus,
                    novel=int(src.old.call(t)not in known and bool(t['args'])),joint=stats['joint'],method=stats['method'],
                    arguments=stats['arguments'],valid=stats['valid'],declared=int(op in names),moved=int(op in moved),guard=int(op in guard),
                    copy=int(y['text'].strip()in known),stopped=int(y['stopped']),inputs=y['inputs'],outputs=y['outputs']))
        print(m,setting,v,len(rows),flush=True)
    return rows,fees,proof
def reduce_rows(m,draws,kinds,rows):
    by=collections.defaultdict(list);meta={};pool=collections.defaultdict(set);samples=collections.defaultdict(set)
    for r in rows:
        a=r['api'];v=r['arm']
        n=(r['draw'],r['kind'],v,r['focus'],a)
        x=tuple(r[k]for k in METRICS)
        for part in (('all','novel')if r['novel']else('all',)):
            by[part,n].append(x)
            samples[part,a].add(r['key'])
        if r['sign']:assert meta.setdefault((a,v),r['sign'])==r['sign']
        assert meta.setdefault(a,(r['at'],r['pair']))==(r['at'],r['pair'])
        if r['pair']>=0:pool[r['at'],r['pair']].add(a)
    assert len(pool)==15 and all(len(v)==2 for v in pool.values())
    order=sorted(pool)
    paired=sorted(set.union(*pool.values()))
    albums=sorted({r['api']for r in rows})
    assert len(albums)==50 and len(paired)==30
    roster,sep=src.control()
    removed=[hx(x)for x in roster+sep]
    groups={'paired':paired,'moved':removed[:4],'guard':removed[4:],'unpaired':[a for a in albums if a not in paired+removed and meta[a][0]<3],
        'last':[a for a in albums if meta[a][0]==3],'all':albums}
    assert len(groups['unpaired'])==1 and len(groups['last'])==13
    perf={k:np.mean(row,axis=0)for k,row in by.items()}
    summaries=[];effects=[];values={}
    for part in ('all','novel'):
        for group,all_names in groups.items():
            names=[a for a in all_names if samples[part,a]]
            if not names:continue
            base=dict(m=m,part=part,group=group,n=sum(len(samples[part,a])for a in names),apis=len(names))
            for kind,draw,v,focus in itertools.product(kinds,draws,src.CELLS,(1,-1)):
                z=np.array([perf[part,(draw,kind,v,focus,a)]for a in names]).mean(0)
                summaries.append(dict(**base,kind=kind,draw=draw,seed=src.SEEDS[draw],arm=v,focus=focus,**dict(zip(METRICS,z,strict=True))))
            if group!='paired':continue
            # Arrays have dimensions tool, seed, assignment, condition, outcome.
            for kind in kinds:
                matrix=[]
                for a in names:
                    def read(d,v,q):return perf[part,(d,kind,v,q,a)]
                    def cells(d,r):
                        x,y='X'+r,'Y'+r
                        assert meta[a,x]==-meta[a,y]
                        lhs,rhs=(x,y)if meta[a,x]==1 else(y,x)
                        return [read(d,lhs,1),read(d,lhs,-1),read(d,rhs,1),read(d,rhs,-1),read(d,'B',1),read(d,'B',-1)]
                    matrix.append([[cells(d,r)for r in '123']for d in draws])
                M=np.asarray(matrix)
                f,b,g,z,u,w=[M[:,:,:,j,:]for j in range(6)]
                match=(f+z)/2;conflict=(b+g)/2;control=(u+w)/2
                for metric,x in [('D',match-conflict),('match',match),('conflict',conflict),('B',control),
                                 ('match-B',match-control),('conflict-B',conflict-control),('plus_plus',f),('plus_minus',b),
                                 ('minus_plus',g),('minus_minus',z),('at_plus',f-g),('at_minus',z-b)]:
                    values[kind,metric]=x
            if set(kinds)=={'P','S'}:values['P-S','D']=values['P','D']-values['S','D']
            rng=np.random.default_rng(17770)
            boot=np.zeros((10000,15))
            for j in range(3):
                ids=[i for i,k in enumerate(order)if k[0]==j]
                n=(3,6,6)[j];assert len(ids)==n
                boot[:,ids]=rng.multinomial(n,np.full(n,1/n),size=10000)/15
            li={a:l for l,a in enumerate(names)}
            for (kind,metric),x in values.items():
                for ds,rr in itertools.product(['mean',*draws],['mean',*'123']):
                    block=x if ds=='mean'else x[:,[draws.index(ds)]]
                    block=block if rr=='mean'else block[:,:,[int(rr)-1]]
                    est=block.mean((1,2))
                    val=est.mean(0)
                    interval=part=='all'and ds==rr=='mean'
                    if interval:
                        sub=np.asarray([np.mean([est[li[a]]for a in sorted(pool[k])],axis=0)for k in order])
                        assert np.allclose(sub.mean(0),val)
                        lo,hi=np.quantile(boot@sub,[.025,.975],axis=0)
                    for j,f in enumerate(METRICS):
                        effects.append(dict(**base,kind=kind,draw=ds,assignment=rr,contrast=metric,metric=f,
                            estimate=val[j],lo=lo[j]if interval else'',hi=hi[j]if interval else'',
                            wins=int((sub[:,j]>0).sum())if interval else''))
            values.clear()
    return dict(effects=effects,means=summaries)
def run(m,draws,kinds):
    assert m in src.t.NAMES and draws=='1'and kinds in ('P','S','PS')
    if m!='olmo7':assert draws=='1'
    rows,fees,evidence=table(m,draws,kinds)
    tables=reduce_rows(m,draws,kinds,rows)
    dest=OUT/m/(draws+'_'+kinds);dest.mkdir(exist_ok=False,parents=True)
    files={k:write(dest/(k+'.csv'),t)for k,t in dict(cases=rows,fees=fees,**tables).items()}
    pins=src.pins(m)
    for file in (Path(__file__),Path(fitted.__file__),Path(grade.__file__)):pins['files'][str(file.resolve().relative_to(ROOT))]=sha(file)
    print('verified',put(dest/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],files=files,models=evidence,pins=pins)))
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])
