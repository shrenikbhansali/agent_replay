"""Check the actual interaction stream, join each learner to the same new tasks."""
from lesson_stream import *
from skill_search import dumpcsv,prior,rooms,interact
from skill_fits_report import compressed,diagnostics,avg
from lesson_room import plan,evaluate,gain
from lesson_flow import survival
import csv,sys
if sys.version_info[:2]==(3,12):sys.path.append(str(ROOT/'.flowdeps'))

ARMS=('charge','uniform','anti','need','greedy')
def runpath(m,s):
    files=list((ROOT/'runs').glob(f'lesson235_{m}_{s}_charge_*/complete.json'))
    assert len(files)==1,files
    return files[0].parent
def verified(dst,m,s,check=True):
    c=load(dst/'complete.json')
    assert c['model']==m and c['seed']==s and c['source']==sha(streamfile(s))
    assert sha(dst/'init.npy')==c['initial'] and c['gap']<.25
    assert list(c['history'])==list(ARMS)
    assert all(sha(dst/'code'/name)==h for name,h in load(dst/'hashes.json').items())
    return c

def snapshots(dst,s,arm,stream,check=True):
    log=[]
    z=np.load(dst/'init.npy').mean(0).astype(float)
    for j in range(ROUNDS):
        k=dst/arm/f'round{j+1}'
        info=load(k/'record.json')
        assert info['steps']['steps']==(j+1)*40 and info['mode']==arm and info['phase']==j+1
        assert all(sha(k/f)==h for f,h in info['files'].items() if check or 'adapter' not in f)
        counts=memory(log)
        p=blend(z,counts,j)
        assert np.allclose(p,np.load(k/'belief.npy'),atol=1e-10)
        entries=load(k/'episodes.json')
        ep=[restore(x['log'])for x in entries]
        if check:
            # Independent restoration under the logged order, then re-sample the controller.
            src=stream[j*WIDTH:(j+1)*WIDTH]
            for e,r,a in zip(ep,src,entries):
                ix=a['top']
                order=[ix[l]for l in a['latent']]+sorted(set(range(len(r.task.types)))-set(ix))
                assert e==r.run(order) and len(e.trace)<=5
                assert len(e.trace)==min(5,len(r.task.types))or e.success
            # Replay with the generating Python 3.12 NumPy 1.26.4 / SciPy 1.13.1 stack.
            import scipy
            assert np.__version__=='1.26.4' and scipy.__version__=='1.13.1'
            logged,again=collect(src,np.load(k/'belief.npy'),counts,s,arm,j)
            diff=sum(v['latent']!=q['latent']for v,q in zip(again,entries))
            print(arm,j+1,'resampled orders different',diff,'of',len(logged),flush=True)
            assert diff==0 and entries==again
        assert len(ep)==WIDTH and sum(len(e.trace)for e in ep)==info['queries']
        log.extend(ep)
        ids,y,offset=training(log,s,j)
        data=np.load(k/'batch.npz')
        assert abs(offset-info['offset'])<1e-10 and np.array_equal(ids,data['ids'])and np.array_equal(y,data['y'])
        z=np.load(k/'grid.npy').mean(0).astype(float)+offset
        assert np.isfinite(z).all()
        yield j+1,z,memory(log),info,ep
def price_replay(t,p,counts,order,mode='charge'):
    h=t.ix
    q=p[:,[t.types[a]for a in order]]
    w=(np.arange(T)!=h)*1.
    if mode=='need':w/=np.sqrt(1+counts[0].sum(1))
    w/=w.sum()
    n=len(order)
    if mode=='busy':return additive(q[h],w@q)
    _,_,member,_,s,a,tt=topology(n)
    miss=np.prod(np.where(member[None,:,:],1-q[:,None,:],1.),axis=2)
    v=-w@miss
    c=np.zeros_like(flat(n))
    c[s,a]=miss[h,s]*(v[tt]-v[s])
    return c
def policies(z,c,j):
    pos,seen=c
    pop=np.log((1+pos.sum(0,keepdims=True))/(1+seen))
    return dict(weights=sigmoid(z),external=sigmoid(table(pos,seen)),coupled=blend(z,c,j),busy=pop)
def one_room(room,s,z,c,j):
    p=policies(z,c,j)
    core=p['coupled']
    t=room.task
    order=rank(t,core,s)[:5]
    hit,u,_,_=evaluate(room,order,core,s)
    n=len(order)
    ref=flat(n)
    c1=price_replay(t,core,c,order)
    prices=dict(coupled=c1,reverse=-c1,weights=price_replay(t,p['weights'],c,order),
                external=price_replay(t,p['external'],c,order),need=price_replay(t,core,c,order,'need'),
                busy=price_replay(t,core,c,order,'busy'),oracle=u['recall'][1])
    greedy=order_flow([range(n)])
    flows=dict(uniform=ref,greedy=greedy,**{k:optimize(v,keep=.1)for k,v in prices.items()})
    t0=survival(ref,hit)
    for kind,f in flows.items():
        t1=survival(f,hit)
        assert kind=='greedy'or np.max(abs(t0-t1))<1e-10
        yield dict(controller=kind,first=1-t1[1],win=1-t1[-1],calls=t1[:-1].sum(),recall=gain(f,u['recall']),
                   success=gain(f,u['success']),distinct=gain(f,u['distinct']),distance=abs(f-ref).sum()/(2*n))
def score_room(r,e,s,b):
    q=b.get(r.index,{})
    return dict(first=int(e.trace[0].hit),success=int(e.success),cost=e.cost,acc=q.get('any_acc',np.nan),
        both=q.get('any_both',np.nan),margin=q.get('any_margin',np.nan),
        unknown=q.get('both_acc',np.nan),uboth=q.get('both_both',np.nan))
def score(m,s):
    tr,te=partition(rooms()[512:],s)
    stream=source235(s)
    assert [v.task for v in stream]==[t.task for t in tr[:len(stream)]]
    dst=runpath(m,s)
    meta=verified(dst,m,s)
    bench=compressed(list(diagnostics(te)),s)
    raw=[];future=[];trajectory=[]
    for arm in ARMS:
        for j,z,c,h,logs in snapshots(dst,s,arm,stream):
            base=dict(model=m,seed=s,collector=arm,phase=j)
            assert h==meta['history'][arm][j-1]
            for i,e in enumerate(logs):
                other=set().union(*(x.visible for x in e.trace))-{e.task.ix}
                trajectory.append(dict(**base,index=i,success=int(e.success),calls=len(e.trace),
                    first=int(e.trace[0].hit),other=len(other),positive=sum(len(x.visible)for x in e.trace)))
            for mode,v in policies(z,c,j).items():
                vals=bench(v)
                for r,e in zip(te,interact(te,v,s)):
                    raw.append(dict(**base,reader=mode,scene=r.scene,index=r.index,held=int(new_target(r.task.name,s)),
                                      **score_room(r,e,s,vals)))
            if j==ROUNDS:
                for r in te:
                    for a in one_room(r,s,z,c,j):
                        future.append(dict(**base,scene=r.scene,index=r.index,**a))
        print('scored',s,m,arm,flush=True)
    for i,tb in zip(['trajectory','reader','harness'],[trajectory,raw,future]):
        dumpcsv(DST/f'loop235_{m}_{s}_{i}.csv',tb)
    print('complete',s,m,len(raw),len(future),len(trajectory))

def summarize(m,item):
    import collections
    fields={'reader':('first','success','cost','acc','both','margin','unknown','uboth'),
            'harness':('first','win','calls','recall','success','distinct','distance'),
            'trajectory':('success','first','calls','other','positive')}[item]
    d=collections.defaultdict(list)
    for s in SEEDS:
        with open(DST/f'loop235_{m}_{s}_{item}.csv')as f:
            for r in csv.DictReader(f):
                assert r['model']==m and int(r['seed'])==s
                key=(r['collector'],int(r['phase']),r.get('reader',r.get('controller','stream')))
                vec=[float(r[x])for x in fields]
                sc=r.get('scene',str(s))
                d[(*key,'all',sc)].append(vec)
                if item=='reader'and r['held']=='1':d[(*key,'held',sc)].append(vec)
    sums=collections.defaultdict(dict)
    for k,v in d.items():sums[k[:-1]][k[-1]]=avg(v)
    result=[];clusters=[];comparison=[]
    for key,cells in sums.items():
        a,j,b,h=key
        ids=sorted(cells)
        x=np.stack([cells[q]for q in ids])
        base=dict(model=m,collector=a,phase=j,use=b,scope=h)
        result.append(dict(**base,n=len(ids),**dict(zip(fields,avg(x)))))
        for sc,r in zip(ids,x):clusters.append(dict(**base,scene=sc,**dict(zip(fields,r))))
        if h=='all' and j==3 and (a=='charge'or b in ('coupled','weights','stream')):
            print(item,a,j,b,' '.join(f'{q:.5f}'for q in avg(x)))
        refs=[('uniform',j,b,h),('greedy',j,b,h),('anti',j,b,h)]
        if item=='reader':refs+=[(a,j,t,h)for t in ['external','weights','busy']]
        if item=='harness':refs+=[(a,j,t,h)for t in ['uniform','external','weights','busy','reverse']]
        if j!=3 or item=='trajectory':continue
        w=np.random.default_rng(235).multinomial(len(ids),[1./len(ids)]*len(ids),size=4000)
        for ref in refs:
            if ref==key:continue
            y=np.stack([sums[ref][q]for q in ids])
            v=x-y;eg=avg(v)
            ci=np.nanquantile(avg(v,w),[.025,.975],axis=0)
            for i,q in enumerate(fields):
                comparison.append(dict(**base,refcollector=ref[0],refuse=ref[2],metric=q,n=np.isfinite(v[:,i]).sum(),
                      mean=eg[i],lo=ci[0,i],hi=ci[1,i]))
    for k,v in zip(['summary','clusters','contrast'],[result,clusters,comparison]):
        if v:dumpcsv(DST/f'loop235_{m}_{item}_{k}.csv',v)
if __name__=='__main__':
    if len(sys.argv)>2:score(sys.argv[1],int(sys.argv[2]))
    else:
        for item in ('trajectory','reader','harness'):summarize(sys.argv[1],item)
