"""Fixed-prompt changes in the value of memory and a refreshed versus stale controller."""
import sqlite3,os,sys,csv,collections,itertools,math
from pathlib import Path
import value741 as study
from value741 import router,src,hx,sha,put,load,np,write,ROOT
PLAN=ROOT/'notes/742_pre.md'
OUT=ROOT/'results/program/743'
def rows(model,arms):
    p=study.OUT/model/('_'.join(arms));lock=load(p/'checked.json')
    assert lock['code'][Path(study.__file__).name]==sha(Path(study.__file__))
    assert lock['files']['cases']==sha(p/'cases.csv')
    seen=collections.defaultdict(lambda:collections.defaultdict(dict))
    with (p/'cases.csv').open()as f:
        for r in csv.DictReader(f):
            i=int(r['checkpoint'])
            if i<3:continue
            v=r['weight'];k=r['key']
            assert i not in seen[v][k]
            seen[v][k][i]={s:z if s in ('api','key','model','weight','selected')else int(z)for s,z in r.items()}
    refs={'741':sha(p/'checked.json')}
    assert set(seen)==set(arms)
    for v in arms:
        assert len(seen[v])==800
        a=src.config(model,'0',v)
        path=router.path(a)
        assert sha(path/'locked.json')==lock['proofs'][v]
        q=load(path/'locked.json')
        assert q['code']==router.pins()and q['decisions']==sha(path/'choices.json')
        calls,z,receipt=router.fitted.access(a)
        assert receipt==q['verified']
        prior,after=calls[2:4]
        assert prior['routes']==after['routes']
        assert {k:x['digest']for k,x in prior['proposals'].items()}=={k:x['digest']for k,x in after['proposals'].items()}
        refs[v]=lock['proofs'][v]
        for k,pair in seen[v].items():
            assert set(pair)=={3,4}and pair[3]['source']==pair[4]['source']
            assert all(pair[3][f]==pair[4][f]for f in ('release','api','repeat','contains','top_method','top_exact','empty'))
            assert pair[3]['installed']==(pair[3]['source']==4)and pair[4]['installed']==0
            assert pair[4]['near_new']==0
    return seen,refs
def measures(pair):
    z={};cross=[]
    for d,r,name in [('D','R','bare'),('F','L','menu')]:
        def give(t,view):return pair[t][view+'_joint']
        def how(t):return ('neither','direct','retrieve','both')[give(t,d)+2*give(t,r)]
        pre=give(3,r)-give(3,d);post=give(4,r)-give(4,d)
        a,b=how(3),how(4)
        changes=dict(help_pre=pre,help_post=post,substitution=pre-post,direct_pre=give(3,d),direct_post=give(4,d),
            read_pre=give(3,r),read_post=give(4,r),direct_gain=give(4,d)-give(3,d),read_gain=give(4,r)-give(3,r),
            both=int(a=='retrieve'and b=='both'),lost=int(a=='retrieve'and b=='neither'),
            still=int(a=='retrieve'and b=='retrieve'),switched=int(a=='retrieve'and b=='direct'))
        assert changes['substitution']==changes['direct_gain']-changes['read_gain']
        for k,x in changes.items():z[name+'_'+k]=x
        cross.append((name,a,b))
    for h in ['age','audit']:
        def pick(t):
            if h=='audit':return pair[t]['selected']
            return 'R'if pair[t]['near_new']else'D'
        scores={str(w)+str(p):pair[w][pick(p)+'_joint']for w in (3,4)for p in (3,4)}
        fees={'cost'+str(w)+str(p):sum(pair[w][pick(p)+'_'+f]for f in ('inputs','outputs'))for w in (3,4)for p in (3,4)}
        delta_pre=scores['34']-scores['33'];delta_post=scores['44']-scores['43']
        stats=dict(**scores,**fees,change_pre=delta_pre,change_post=delta_post,
            interaction=delta_post-delta_pre,switched=int(pick(3)!=pick(4)),rate_pre=int(pick(3)=='R'),rate_post=int(pick(4)=='R'))
        for k,x in stats.items():z[h+'_'+k]=x
    return z,cross
def estimate(model,v,data):
    cohort=collections.defaultdict(set)
    grouped=collections.defaultdict(lambda:collections.defaultdict(list));tab=collections.Counter()
    for k,pair in sorted(data.items()):
        row=pair[3];nm=row['api'];at=row['source'];cohort[at].add(nm)
        z,cross=measures(pair)
        base='recent'if at==4 else'earlier'
        for lab in ('all',base):
            labels=[lab]
            if not row['repeat']and not row['empty']:labels.append(lab+'_novel')
            if not row['contains']:labels.append(lab+'_absent')
            if row['contains']:labels.append(lab+'_stored')
            for g in labels:
                grouped[g][nm].append(z)
                for u,l,r in cross:tab[g,u,l,r]+=1
    assert [len(cohort[d])for d in range(1,5)]==[12,13,12,13]
    rng=np.random.default_rng(11741)
    w={}
    for d in sorted(cohort):
        ids=sorted(cohort[d])
        mat=rng.multinomial(len(ids),[1/len(ids)]*len(ids),10000)
        w.update(dict(zip(ids,mat.T)))
    effects=[];transitions=[];boot={};mu={}
    def emit(lab,m,n,delta,post):
        lo,hi=np.quantile(post,[.025,.975],axis=0)if post is not None else('','')
        prefix=dict(model=model,weight=v,cohort=lab,apis=m,n=n)
        for j,f in enumerate(metrics):
            effects.append(dict(**prefix,metric=f,value=delta[j],lo=lo[j]if post is not None else'',hi=hi[j]if post is not None else''))
    metrics=list(z)
    for lab,table in sorted(grouped.items()):
        ids=sorted(table);n=sum(map(len,table.values()))
        y=np.array([np.mean([[x[f]for f in metrics]for x in table[k]],axis=0)for k in ids])
        mu[lab]=y.mean(0)
        if lab in ('all','recent','earlier'):
            assert n=={'all':800,'recent':208,'earlier':592}[lab]
            weights=np.array([w[k]for k in ids]).T/len(ids)
            assert np.allclose(weights.sum(1),1)
            boot[lab]=weights@y
        emit(lab,len(table),n,mu[lab],boot.get(lab))
        for u in ('bare','menu'):
            cells=('both','retrieve','direct','neither')
            assert sum(tab[lab,u,l,r]for l,r in itertools.product(cells,repeat=2))==n
            for l in cells:
                prior=sum(tab[lab,u,l,r]for r in cells)
                for r in cells:
                    value=tab[lab,u,l,r]
                    transitions.append(dict(model=model,weight=v,cohort=lab,prompt=u,before=l,after=r,population=n,prior=prior,
                                            count=value,conditional=value/prior if prior else''))
    emit('recent-earlier',50,800,mu['recent']-mu['earlier'],boot['recent']-boot['earlier'])
    return effects,transitions
def main(m,arms):
    source,proof=rows(m,arms)
    first=[];second=[]
    for v in arms:
        a,b=estimate(m,v,source[v])
        first.extend(a);second.extend(b)
    p=OUT/m/('_'.join(arms));p.mkdir(parents=True,exist_ok=False)
    files={'effects':write(p/'effects.csv',first),'transitions':write(p/'transitions.csv',second)}
    print('verified',put(p/'checked.json',dict(proofs=proof,code=sha(Path(__file__)),plan=sha(PLAN),files=files,job=os.environ['SLURM_JOB_ID'])))
def test():
    data={}
    for d,n in enumerate((12,13,12,13),1):
        for j in range(n):
            for x in range(16):
                pair={}
                for s in (3,4):
                    z=dict(api=str((d,j)),source=d,repeat=0,empty=0,contains=False,
                        selected='D'if s==4 else'R',near_new=int(s==3 and d==4))
                    for v in src.VIEWS:
                        z[v+'_inputs']=10;z[v+'_outputs']=3
                        z[v+'_joint']=int(v in 'RL'or s==4 or d!=4)
                    pair[s]=z
                data[d,j,x]=pair
    result,table=estimate('mock','B',data)
    y=next(r for r in result if r['metric']=='bare_substitution'and r['cohort']=='recent-earlier')
    assert np.allclose([y['value'],y['lo'],y['hi']],1)
    ans=next(r for r in table if r['prompt']=='bare'and r['cohort']=='recent'and r['before']=='retrieve'and r['after']=='both')
    assert ans['count']==208 and ans['conditional']==1
    print('passed hand-computed retrieval dependence and transitions')
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1:]==['test']:test()
    else:main(sys.argv[1],sys.argv[2:])
