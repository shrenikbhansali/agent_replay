"""SuperNI metrics conditional on fixed learners, prompts shared across both curricula."""
import sqlite3,os,sys,csv,itertools,collections
import stream892 as run
from stream892 import ROOT,Path,hx,load,put,sha,config,plan
import numpy as np
from trace499 import norm
OUT=ROOT/'results/program/893'
OUTCOMES=('published','exact','copy','hit_cap','length')
def write(p,rows):
    with p.open('x')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return sha(p)
def seal(m):
    assert m in plan.MODELS
    fs=[run.dest(config(m,o,v))/'checked.json'for o in plan.ORDERS for v in plan.ARMS]
    assert len(set(fs))==14 and all(p.is_file() for p in fs)
    proofs={str(p.relative_to(ROOT)):sha(p)for p in fs}
    tab={};fees=[];states=[]
    for o in plan.ORDERS:
        first=None;shared=None
        for v in plan.ARMS:
            a=config(m,o,v);answers,z,tag=run.access(a)
            assert set(answers)=={'7','15'}
            assert tag==proofs[str((run.dest(a)/'checked.json').relative_to(ROOT))]
            init=z['initial'];meter=[t['history']['shared']for t in z['bills']]
            if first is None:first=init;shared=meter
            assert first==init and meter==shared
            assert sum(x['n']for x in meter)==6360
            info=dict(model=m,order=o,arm=v,gpu=z['job'])
            states.append(dict(**info,init=init,first=z['states'][0],second=z['states'][1],end=z['states'][-1]))
            fees.append(dict(**info,**{k:sum(z[k]for z in meter)for k in ('n','inp','out','padded')},
                       read=sum(b['charge'].get('n',0)for b in z['bills']),
                       inputs=sum(b['charge'].get('inputs',0)for b in z['bills']),
                       outputs=sum(b['charge'].get('outputs',0)for b in z['bills']),
                       seconds=z['elapsed'],peak=z['peak']))
            assert fees[-1]['read']==2112
            tab[o,v]=answers
    assert len({x['init']for x in states})==1
    return proofs,tab,fees,states
def components(x,s):
    # [query,history,display,metric]. Pairs differ in which field is last.
    assert x.shape[1:3]==(7,4)
    d,f,r,l=(x[:,1:,i]for i in range(4))
    w=x[:,1:].mean(1)
    result={'assigned':w.mean(1),'B':x[:,0].mean(1)}
    result['B-assigned']=result['B']-result['assigned']
    for i,v in enumerate(plan.VIEWS):
        result[v]=w[:,i];result['B'+v]=x[:,0,i]
    if s is not None:
        s=np.asarray(s).reshape(1,6,1)
        assert np.all(abs(s)==1)and np.all(s[:,::2]==-s[:,1::2])
        a=(d-f)*s;b=(l-r)*s
        y=np.where(s==1,d+l,f+r)/2
        z=np.where(s==1,f+r,d+l)/2
        assert np.allclose((a+b)/2,y-z)and np.allclose((y+z).mean(1)/2,result['assigned'])
        result.update(familiar=y.mean(1),conflict=z.mean(1),J=(y-z).mean(1),
           without=a.mean(1),example=b.mean(1))
        for j in range(3):result['J'+str(j+1)]=(y-z)[:,2*j:2*j+2].mean(1)
    return result
def grade(m,tab,truth,metric):
    texts=load(plan.ASSESS)
    train={r['id']:r['answer']for xs in load(plan.TRAIN).values()for r in xs}
    assert set(truth)=={r['id']for xs in texts.values()for r in xs}and not set(train)&set(truth)
    near=load(plan.path(m))['data']['nearest']
    clean={t:np.array([norm(truth[k])!=norm(train[near[k]])for k in [x['id']for x in texts[t]]])for t in texts}
    full={};counts=[]
    for o in plan.ORDERS:
        seq=plan.order(o)
        signs={v:plan.assigned(o,v)for v in plan.ARMS[1:]}
        for n in plan.READ:
            for v in plan.ARMS:
                assert set(tab[o,v][str(n)])=={b+r['id']for t in seq[:n]for r in texts[t]for b in plan.VIEWS}
            for j,t in enumerate(seq[:n]):
                ids=[x['id']for x in texts[t]]
                assert len(ids)==24
                a=np.zeros((24,7,4,len(OUTCOMES)))
                for i,k in enumerate(ids):
                    g=truth[k];match=norm(train[near[k]])
                    for u,v in enumerate(plan.ARMS):
                        for h,cell in enumerate(plan.VIEWS):
                            z=tab[o,v][str(n)][cell+k]
                            s=z['text'];assert z['support']==near[k]
                            a[i,u,h]=[metric(t,s,g),norm(s)==norm(g),norm(s)==match,1-z['stop'],z['out']]
                assert np.all(np.isfinite(a))and np.all((a[:,:,:,:4]>=0)&(a[:,:,:,:4]<=1))
                assert np.all((1<=a[:,:,:,4])&(a[:,:,:,4]<=256))
                earlier=j<n-1
                full[o,n,t]=components(a,[signs[v][t]for v in plan.ARMS[1:]]if earlier else None)
                counts.append(dict(model=m,order=o,n=n,task=t,at=j+1,earlier=int(earlier),
                                   unique=len(ids),new=int(clean[t].sum()),caps=int(a[:,:,:,3].sum()),
                                   answers=24*7*4,outputs=int(a[:,:,:,4].sum())))
            print('graded',m,o,n,flush=True)
    return full,clean,counts
def analyze(m,full,clean):
    # One draw per question across all orders and histories, with task held fixed.
    rng=np.random.default_rng(11891)
    draws={t:rng.multinomial(24,[1/24]*24,size=10000)/24 for t in sorted(clean)}
    granular=[];effects=[]
    for (o,n,t),fields in full.items():
        for key,a in fields.items():
            granular.append(dict(model=m,order=o,stage=n,task=t,endpoint=key,
                                 **dict(zip(OUTCOMES,a.mean(0),strict=True))))
    for n,oset,scope in itertools.product(plan.READ,['7','8','78'],['earlier','current','all']):
        def tasks(o):
            seq=plan.order(o)
            if scope=='current':return seq[n-1:n]
            return seq[:n-int(scope=='earlier')]
        pick=[(o,n,t)for o in oset for t in tasks(o)]
        names=sorted(set.intersection(*(set(full[p])for p in pick)))
        assert ('J'in names)==(scope=='earlier')
        for subset in ('all','different'):
            selected=[p for p in pick if subset=='all'or clean[p[-1]].any()]
            if not selected:continue
            vals=[];boot=[];included=0
            for p in selected:
                t=p[-1]
                keep=np.ones(24,dtype=bool)if subset=='all'else clean[t]
                a=np.stack([full[p][k][keep]for k in names],1)
                vals.append(a.mean(0));included+=int(keep.sum())
                if subset=='all':
                    # Only the predeclared all-question population receives intervals.
                    boot.append(draws[t]@a[:,:,0])
            mu=np.mean(vals,0)
            if boot:
                lo,hi=np.quantile(np.mean(boot,0),[.025,.975],axis=0)
            for j,key in enumerate(names):
                effects.append(dict(model=m,orders=oset,stage=n,scope=scope,subset=subset,endpoint=key,
                   task_order_pairs=len(selected),task_count=len({p[-1]for p in selected}),appearances=included,
                   **dict(zip(OUTCOMES,mu[j],strict=True)),lo=lo[j]if boot else'',hi=hi[j]if boot else''))
            def val(k):return mu[names.index(k)]
            if scope=='earlier':
                assert np.allclose(val('J'),val('familiar')-val('conflict'))
                assert np.allclose(val('J'),(val('without')+val('example'))/2)
                assert np.allclose(val('J'),np.mean([val('J'+str(j))for j in range(1,4)],axis=0))
    return effects,granular

def planted():
    full={};clean={t:np.arange(24)>4 for t in plan.order('7')}
    for o,n in itertools.product(plan.ORDERS,plan.READ):
        for j,t in enumerate(plan.order(o)[:n]):
            a=np.zeros((24,7,4,5));a[:,0]=.25
            s=[plan.assigned(o,v)[t]for v in plan.ARMS[1:]]if j<n-1 else None
            if s:
                for u,f in enumerate(s,1):
                    a[:,u,[0,3]if f==1 else[1,2]]=1
            full[o,n,t]=components(a,s)
    effects,_=analyze('test',full,clean)
    for r in effects:
        h=r['endpoint']
        if h in ('J','J1','J2','J3','familiar','without','example'):
            assert r['published']==1 and (r['lo']==''or abs(r['lo']-1)<1e-8)
        if h=='conflict':assert r['published']==0
        if h=='B-assigned'and r['scope']=='earlier':assert r['published']==-.25
    print('Recovered all planted effects')
def main(m):
    import score503 as old
    old.test()
    planted()
    if m=='test':return
    pins,tab,fees,states=seal(m)
    assert sha(plan.META)==plan.SPLIT
    key=plan.SRC/'hidden.json'
    assert sha(key)==load(plan.META)[key.name]
    full,clean,counts=grade(m,tab,load(key),old.score)
    effects,granular=analyze(m,full,clean)
    assert pins=={k:sha(ROOT/k)for k in pins}
    d=OUT/m;d.mkdir(exist_ok=False,parents=True)
    files={name:write(d/(name+'.csv'),z)for name,z in [('effects',effects),('tasks',granular),('counts',counts),('fees',fees),('states',states)]}
    z=dict(job=os.environ['SLURM_JOB_ID'],pins=pins,answers=sha(key),files=files,code=sha(Path(__file__)),
           scorer=sha(Path(old.__file__)),environment=sha(old.WHEELS))
    print('verified',put(d/'checked.json',z))
if __name__=='__main__':os.umask(0o077);main(sys.argv[1])
