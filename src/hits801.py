"""Independent join after ranking. API weights match study 741."""
import sqlite3,os,csv,collections,itertools
import lookup800 as lookup
from lookup800 import ROOT,Path,load,hx,sha,put,np,orig,METHODS
import value741 as old
from value741 import syntax,write
OUT=ROOT/'results/program/801'
KEYS=['tool1','tool2','call1','call2','ceiling','near_new','different']
ORIG=old.OUT/'olmo7/B_D_R_F_L/cases.csv'
def score():
    maps,sealed=lookup.read();syntax.test()
    truth=syntax.tape()
    assert len(truth)==800
    with ORIG.open()as f:
        base={(int(x['checkpoint'])-1,x['key']):x for x in csv.DictReader(f)if x['weight']=='B'}
    assert len(base)==2592
    taught={orig.call(x)for x in orig.old.state(3)[1]}
    rows=[]
    for (i,k),v in sorted(base.items()):
        j=min(3,i+1);g=truth[k];op=g['action'];y=orig.call(g);m=hx(op)
        docs={z['key']:z for z in orig.memory(j)}
        allowed={orig.call(d)for d in docs.values()}
        assert (m,j+1,g['at']+1)==(v['api'],int(v['release']),int(v['source']))
        inside=int(y in allowed)
        entry=dict(key=k,api=m,checkpoint=i+1,source=g['at']+1,installed=int(g['at']>i),
                   contains=inside,repeat=int(y in taught),empty=int(not g['args']))
        assert all(int(v[q])==entry[q]for q in ('installed','contains','repeat','empty'))
        for rule in METHODS:
            d,e=[docs[x]for x in maps[j][k][rule]]
            assert d['at']<=j and e['at']<=j and k not in (d['key'],e['key'])
            tt=[a['action']==op for a in (d,e)]
            exact=[orig.call(a)==y for a in (d,e)]
            assert all(not hit or yes for hit,yes in zip(exact,tt,strict=True))
            stats=dict(tool1=int(tt[0]),tool2=int(any(tt)),call1=int(exact[0]),call2=int(any(exact)),
                       ceiling=inside,near_new=int(d['at']>i),different=int(d['action']!=e['action']))
            if rule=='W':
                assert [stats[z]for z in ['tool1','call1','call2','near_new']]==[int(v[z])for z in ['top_method','top_exact','near_possible','near_new']]
            entry.update({rule+'_'+h:a for h,a in stats.items()})
        rows.append(entry)
    return rows,sealed
def summarize(rows):
    folds=collections.defaultdict(lambda:collections.defaultdict(lambda:collections.defaultdict(list)))
    cohorts=collections.defaultdict(set)
    for k,v in enumerate(rows):
        cohorts[v['source']].add(v['api'])
        for tag in old.contexts(v):folds[tag][v['checkpoint']][v['api']].append(k)
    apis=sorted(set.union(*cohorts.values()))
    assert len(apis)==50
    rng=np.random.default_rng(11741);boot=np.zeros((10000,50))
    for j,group in sorted(cohorts.items()):
        n=len(group)
        boot[:,[apis.index(x)for x in sorted(group)]]=rng.multinomial(n,[1/n]*n,10000)
    vals=np.array([[[v[r+'_'+h]for h in KEYS]for r in METHODS]for v in rows],float)
    assert vals.shape==(2592,4,len(KEYS))
    means=[];effects=[];stage=[]
    for tag,d in sorted(folds.items()):
        sums=np.zeros((50,len(METHODS),len(KEYS)));mass=np.zeros(50);used=set();n=0
        for step,grp in sorted(d.items()):
            units=[]
            for a,ix in grp.items():
                mu=vals[ix].mean(0)
                u=apis.index(a)
                scale=1/(len(d)*len(grp))
                sums[u]+=scale*mu;mass[u]+=scale
                used.update(rows[x]['key']for x in ix)
                units.append(mu);n+=len(ix)
            for r,v in zip(METHODS,np.mean(units,axis=0),strict=True):
                stage.append(dict(group=tag,checkpoint=step,rule=r,apis=len(grp),**dict(zip(KEYS,v,strict=True))))
        meta=dict(group=tag,n=n,unique=len(used),apis=int((mass>0).sum()),stages=len(d))
        assert np.isclose(mass.sum(),1)
        point=sums.sum(0)
        assert np.all(point[:,0]<=point[:,1]+1e-9)and np.all(point[:,3]<=point[:,4]+1e-9)
        for rule,v in zip(METHODS,point,strict=True):
            means.append(dict(**meta,rule=rule,**dict(zip(KEYS,v,strict=True))))
        if tag not in ('mixed','new','earlier','end'):continue
        assert n==dict(mixed=1792,new=608,earlier=1184,end=800)[tag]and np.allclose(boot@mass,1)
        cube=(boot@sums.reshape(50,-1)).reshape(len(boot),4,len(KEYS))
        for a,b in itertools.combinations(range(len(METHODS)),2):
            for q,h in enumerate(KEYS[:4]):
                lo,hi=np.quantile(cube[:,b,q]-cube[:,a,q],[.025,.975])
                effects.append(dict(**meta,contrast=METHODS[b]+'-'+METHODS[a],metric=h,point=point[b,q]-point[a,q],lo=lo,hi=hi))
    return dict(cases=rows,stage=stage,effects=effects,means=means)
if __name__=='__main__':
    os.umask(0o077)
    x,proof=score()
    reports=summarize(x)
    OUT.mkdir(parents=True,exist_ok=False)
    files={k:write(OUT/(k+'.csv'),v)for k,v in reports.items()}
    print(put(OUT/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],proof=proof,files=files,
        pins={str(p.relative_to(ROOT)):sha(p)for p in map(Path,[__file__,old.__file__,syntax.__file__,ORIG])})))
