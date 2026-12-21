"""Analyze the predeclared 879 branches. Read the key only after checking all 51 histories."""
import sqlite3,os,sys,collections,itertools,math,csv,gzip,io
import numpy as np
import carry883 as runs
from carry883 import ROOT,Path,hx,load,put,sha,inp,start,ARMS,VIEWS,METHODS,source,weights
from grade712 import call,check,write
OUT=ROOT/'results/program/884'
METRICS=('joint','method','arguments','valid','declared','copies','strict','inputs','outputs')
DESIGN=inp.src.design
RULES=['0']+[v+str(i)for i in (1,2)for v in METHODS]
FITS=('X1','Y1','X2','Y2','X3','Y3','B')
assert set(FITS)==set(ARMS)and VIEWS==tuple('DFRL')and METHODS=='TICUDH'
def seal(m):
    assert m in ('olmo1','olmo7')
    fs=[start.dest(m,u)/'checked.json'for u in FITS]+[runs.dest(m,u,v)/'checked.json'for u in FITS for v in runs.arms(u)]
    assert len(fs)==len(set(fs))==51
    missing=[str(p)for p in fs if not p.is_file()]
    if missing:raise RuntimeError(('incomplete panel',len(missing),missing[:3]))
    proofs={str(p.relative_to(ROOT)):sha(p)for p in fs}
    tab={};fees=[];num=[];cohort=set()
    for u in FITS:
        r,w,sig,exp=runs.identity(m,u)
        if not cohort:cohort=set(r['paired'])
        assert len(cohort)==32 and cohort==set(r['paired'])
        data=start.dest(m,u);initial=load(data/'checked.json')
        first=load(start.folder(m,u,initial['gpu'])/'sealed.json')['bills']['one']
        tab[u,'0']=load(data/'responses.json')
        invariants=None;orig={}
        for v in runs.arms(u):
            q,z,d=runs.access(m,u,v,sig)
            assert d==proofs[str((runs.dest(m,u,v)/'checked.json').relative_to(ROOT))]
            assert len(q)==len(z['bills'])==2
            if v=='T':orig=z
            for i,item in enumerate(z['bills'],1):
                h=v+str(i);p=item['practice'];counts=item['counts']
                tab[u,h]=q[i-1]
                if i==1:
                    assert item['experience']==hx(exp)and counts==exp['ledger']
                    frozen={k:x for k,x in p.items()if k not in ('credit','after')}
                    if invariants is None:invariants=frozen
                    assert frozen==invariants
                else:
                    bill=z['bills'][0]['proposals']['two']
                assert p['n']==4*counts['covered']and p['total_credit']==counts['accepted']
                assert counts['total']==1472
                a=p['movement'][v if v!='N'else'T']
                b=first if i==1 else bill
                fees.append(dict(model=m,fit=u,branch=v,cycle=i,**counts,**{k:p[k]for k in ('n','inp','out','padded','steps')},
                    log_inputs=b['inputs'],log_outputs=b['outputs'],moved=a['moved'],changed_steps=a['steps'],
                    **{'observed_'+v:x for v,x in zip(VIEWS,p['before'],strict=True)},
                    **{'credit_'+v:x for v,x in zip(VIEWS,p['after'],strict=True)}))
                if v=='N':
                    assert z['bills'][0]['practice']==orig['bills'][0]['practice']
                    a1=tab[u,'T'+str(i)];a2=q[i-1]
                    num.append(dict(model=m,fit=u,cycle=i,adapters_equal=int(orig['adapters'][i-1]==z['adapters'][i-1]),
                        text_diff=sum(a1[h]['text']!=a2[h]['text']for h in a1),n=len(a1)))
        print('sealed',m,u,len(tab),flush=True)
    assert len(tab)==95 and len(fees)==88 and len(num)==4
    _,pairs=start.public(r,'end')
    ask={p for z in pairs.values()for p in z.values()}
    assert len(ask)==1840 and all(set(d)==ask for d in tab.values())
    dig={h:a['digest']for h,a in tab['B','0'].items()}
    assert all(all(a['digest']==dig[h]for h,a in d.items())for d in tab.values())
    assert proofs=={str(p.relative_to(ROOT)):sha(p)for p in fs}
    return proofs,tab,pairs,fees,num,cohort
def grade(m):
    proofs,tab,pairs,fees,num,cohort=seal(m)
    # First access to the fresh assessment key. Same rule on each model size.
    lock=load(source.LOCK)
    def answer(tag):
        p=source.OUT/(tag+'_truth.json')
        assert sha(p)==lock['files'][tag+'_truth']
        a=load(p);assert len(a)==source.NUM[tag]
        return a
    truth=answer('end')
    assert set(pairs)=={x['key']for x in truth}and len(truth)==460
    known={call(x)for x in inp.BASIC.old.state(3)[1]}
    bank=[{call(z)for z in answer(w)}for w in ('one','two')]
    names=set(inp.BASIC.old.state(3)[0]);assert len(names)==50
    hist=DESIGN.assignments('X1');meta=[];values=[]
    order=list(tab)
    for g in truth:
        k=g['key'];name=g['action'];api=hx(name);at=g['at']
        assert lock['tools'][source.hx(name)]==at
        pair=-1
        if api in cohort:
            assert hist[api]['stage']==at
            pair=hist[api]['pair']
        a=call(g);novel=int(bool(g['args'])and a not in known)
        meta.append(dict(key=k,api=api,at=at,pair=pair,novel=novel,empty=int(not g['args']),teaching=int(a in known),
            practice1=int(a in bank[0]),practice2=int(a in bank[1]),fresh=int(novel and a not in bank[0]and a not in bank[1])))
        values.append([])
        for cell in order:
            views=[]
            for v in VIEWS:
                s=tab[cell][pairs[k][v]];op,x=check(s,g)
                x.update(inputs=s['inputs'],outputs=s['outputs'],declared=int(op in names),copies=int(s['text'].strip()in known))
                views.append([x[y]for y in METRICS])
            values[-1].append(views)
    val=np.array(values,dtype=np.int32)
    assert val.shape==(460,95,4,len(METRICS))
    for row in num:
        x,y=[val[:,order.index((row['fit'],v+str(row['cycle']))),:,0]for v in 'TN']
        row.update(score_diff=int((y!=x).sum()),net=int((y-x).sum()))
    return proofs,order,meta,val,fees,num

def sampling(labels):
    # Every resample has the same number of units in each introduction batch.
    rng=np.random.default_rng(804884);w=np.zeros((10000,len(labels)))
    for j in sorted({h[0]for h in labels}):
        ids=[i for i,v in enumerate(labels)if v[0]==j];n=len(ids)
        w[:,ids]=rng.multinomial(n,[1/n]*n,len(w))
    assert (w.sum(1)==len(labels)).all()
    return w/len(labels)

def identifiers(meta,paired):
    return [(x['at'],x['pair']if paired else x['api'])for x in meta]

def average(meta,a,paired):
    # Average examples per API, then APIs within each pair. A rare stratum can
    # lack examples from one partner. Weight pairs by represented tools there.
    by=collections.defaultdict(list);by_api=collections.defaultdict(list)
    for i,x in enumerate(meta):by_api[x['api']].append(i)
    ids=identifiers(meta,paired)
    for k,ind in sorted(by_api.items()):
        key=ids[ind[0]]
        assert all(ids[i]==key for i in ind)
        by[key].append(a[ind].mean(0))
    labels=sorted(by);weights=np.array([len(by[z])for z in labels],float)
    arr=np.stack([np.mean(by[z],axis=0)for z in labels])
    return labels,arr,weights/weights.sum()
def assignment(meta):
    maps=[DESIGN.assignments(u)for u in FITS[:6]]
    return np.array([[d[x['api']]['sign']for d in maps]for x in meta],dtype=np.int8)
def aligned(x,sign):
    # q, fits, rules, views, metrics -> q, fits, rules, endpoints, metrics
    assert np.all(sign[:,::2]==-sign[:,1::2])and np.all(abs(sign)==1)
    pair=sign[:,:,None,None,None]*weights.SIGNS[None,None,None,:,None]
    yes=np.sum(x*(pair==1),axis=3)/2;no=np.sum(x*(pair==-1),axis=3)/2
    assert np.allclose((yes+no)/2,x.mean(3))
    return np.stack([yes,no,yes-no],axis=3)
def deploy(z):
    # Min is computed over the four display means *within* each fit,
    # after gathering the tasks in each resampled set.
    return np.concatenate([z,z.mean(-2,keepdims=True),z.min(-2,keepdims=True)],axis=-2)
def analyze(m,order,meta,val):
    db=collections.defaultdict(list)
    ids=np.array([[order.index((u,h))for h in RULES]for u in FITS])
    x=val[:,ids]
    presign=assignment([a for a in meta if a['pair']>=0])
    for i in (0,1,2):
        assert np.array_equal(presign[:,2*i],-presign[:,2*i+1])
    assert sum(1 for a in meta if a['pair']>=0)==320
    for paired in (True,False):
        panels=['all','novel','fresh']if paired else ['all','novel','fresh','new1','new2','incoming']
        for panel in panels:
            def keep(r):
                if paired and r['pair']<0:return False
                if panel=='all':return True
                if panel=='incoming':return r['at']==3
                if panel=='new1':return r['novel']and not r['practice1']
                if panel=='new2':return r['novel']and not r['practice2']
                return r[panel]
            ix=[j for j,z in enumerate(meta)if keep(z)]
            if not ix:continue
            rows=[meta[j]for j in ix];mode='signed'if paired else 'serving'
            physical=x[ix]
            a=aligned(physical[:,:6],assignment(rows))if paired else physical
            names=['familiar','conflict','J']if paired else [*VIEWS,'mean','min']
            keys,unit,wt=average(rows,a,paired)
            na=len({r['api']for r in rows})
            if panel=='all':
                assert (len(keys),na,len(rows))==((16,32,320)if paired else(46,46,460))
                assert np.allclose(wt,1/len(keys))
            info=dict(model=m,mode=mode,panel=panel,n=len(rows),apis=na,clusters=len(keys))
            mu=np.tensordot(wt,unit,axes=1)
            if not paired:mu=deploy(mu)
            for u,b in zip(FITS[:len(mu)],mu,strict=True):
                for h,w in zip(RULES,b,strict=True):
                    for name,r in zip(names,w,strict=True):
                        db['fits'].append(dict(**info,fit=u,rule=h,endpoint=name,**dict(zip(METRICS,r,strict=True))))
            if panel=='all'and paired:
                for key,vec in zip(keys,unit,strict=True):
                    for h,z in zip(RULES,vec.mean(0),strict=True):
                        db['pairs'].append(dict(**info,stage=key[0],pair=key[1],rule=h,
                              **dict(zip(names,z[:,0],strict=True))))
            draws=sampling(keys)
            if paired and na!=2*len(keys):
                draws=draws*wt;draws=draws/draws.sum(1,keepdims=True)
            sets={'pool':list(range(6))}
            if not paired:sets['B']=[6]
            if panel=='all':sets.update({'rep'+str(i+1):[2*i,2*i+1]for i in range(3)})
            tests=[]
            for stage in ('1','2'):
                for v in METHODS:
                    tests.append((v+stage,'0'))
                    if v!='T':tests.append(('T'+stage,v+stage))
                    if v not in 'TU':tests.append((v+stage,'U'+stage))
                    if v in 'ICH':tests.append((v+stage,'D'+stage))
                    if stage=='2':tests.append((v+stage,v+'1'))
            # Intervals are paired, with 10,000 resamples and one shared draw
            # matrix across every branch and display of a fixed population.
            for col,metric in enumerate(METRICS):
                if metric!='joint'and panel not in ('all','novel','fresh'):continue
                u=unit[...,col]
                sim=(draws@u.reshape(len(keys),-1)).reshape((len(draws),)+u.shape[1:])
                if not paired:sim=deploy(sim[...,None])[...,0]
                for block,pick in sets.items():
                    if block.startswith('rep')and metric!='joint':continue
                    y=mu[pick,...,col].mean(0);b=sim[:,pick].mean(1)
                    desc=dict(**info,block=block,metric=metric)
                    lo,hi=np.quantile(b,[.025,.975],axis=0)
                    for i,h in enumerate(RULES):
                        for t,name in enumerate(names):
                            db['levels'].append(dict(**desc,rule=h,endpoint=name,value=y[i,t],lo=lo[i,t],hi=hi[i,t]))
                    if metric!='joint'and panel!='all':continue
                    for h1,h0 in tests:
                        ix1,ix0=RULES.index(h1),RULES.index(h0)
                        lo,hi=np.quantile(b[:,ix1]-b[:,ix0],[.025,.975],axis=0)
                        for t,name in enumerate(names):
                            db['effects'].append(dict(**desc,rule=h1,baseline=h0,endpoint=name,value=y[ix1,t]-y[ix0,t],lo=lo[t],hi=hi[t]))
            print('analyzed',info,flush=True)
    return db

def verify(db,meta,order,val):
    # Independent, loop-based readout of the primary estimand at each fit.
    assignments={u:DESIGN.assignments(u)for u in FITS[:-1]}
    def extract(dataset,**query):
        q=[r for r in db[dataset]if r['mode']=='signed'and r['panel']=='all'and r['metric']=='joint'and r['block']=='pool'
            and all(r[k]==v for k,v in query.items())]
        assert len(q)==1
        return q[0]['value']
    J={}
    for h in RULES:
        ys=collections.defaultdict(list)
        for ix,x in enumerate(meta):
            if x['pair']<0:continue
            for u,d in assignments.items():
                sign=d[x['api']]['sign']
                for j,v in enumerate(VIEWS):
                    ys[(v in 'DL')==(sign==1)].append(val[ix,order.index((u,h)),j,0])
        assert len(ys[True])==len(ys[False])==320*6*2
        a,b=np.mean(ys[True]),np.mean(ys[False]);J[h]=a-b
        for name,x in zip(('familiar','conflict','J'),(a,b,a-b),strict=True):
            assert abs(extract('levels',rule=h,endpoint=name)-x)<1e-10
    for i in '12':
        assert abs(extract('effects',rule='T'+i,baseline='I'+i,endpoint='J')-(J['T'+i]-J['I'+i]))<1e-10
    for row in db['levels']:
        assert row['lo']<=row['hi']
        if row['endpoint']=='min':
            assert row['mode']=='serving'
    return J
def planted():
    z=load(inp.path('olmo7'));idx=DESIGN.assignments('X1')
    meta=[];remaining=14
    for api in z['paired']+['fake'+str(i)for i in range(remaining)]:
        t=idx.get(api,dict(stage=3,pair=-1))
        for j in range(10):
            meta.append(dict(key=hx([api,j]),api=api,at=t['stage'],pair=t['pair'],novel=int(j!=3),fresh=int(j==5),
                practice1=j<3,practice2=j>=7))
    assert len(meta)==460
    order=[(u,h)for u in FITS for h in RULES]+[(u,'N'+s)for u in FITS[:2]for s in '12']
    val=np.zeros((460,len(order),4,len(METRICS)),int)
    grid=assignment(meta[:320])
    for i,u in enumerate(FITS[:6]):
        for h in ('T1','I1','U1'):
            v=order.index((u,h))
            mask=grid[:,i,None]==weights.SIGNS
            val[:320,v,:,0]=mask if h=='T1'else 1-mask if h=='I1'else np.ones_like(mask)
    # Opposite per-fit worst displays. The pooled minimum would be 1/2, but
    # the prespecified per-fit minimum must be zero even after resampling.
    for i,u in enumerate(FITS[:6]):
        val[:,order.index((u,'D1')),:,0]=np.array([0,1,1,0])if i%2 else np.array([1,0,0,1])
    db=analyze('sim',order,meta,val)
    J=verify(db,meta,order,val)
    assert (J['T1'],J['I1'],J['U1'])==(1,-1,0)
    for row in db['levels']:
        if row['rule']=='D1'and row['metric']=='joint'and row['endpoint']=='min':
            assert row['value']==row['lo']==row['hi']==0
    for row in db['effects']:
        if row['rule']=='T1'and row['baseline']=='I1'and row['metric']=='joint'and row['endpoint']=='J':
            assert np.allclose([row['value'],row['lo'],row['hi']],2)
    print('passed',sha(Path(__file__)),J,flush=True)
def run(m):
    proofs,order,meta,val,fees,num=grade(m)
    db=analyze(m,order,meta,val)
    J=verify(db,meta,order,val)
    db.update(fees=fees,meta=meta,numerics=num)
    folder=OUT/m;folder.mkdir(parents=True,exist_ok=False)
    files={k:write(folder/(k+'.csv'),v)for k,v in db.items()}
    np.savez_compressed(folder/'val.npz',values=val,labels=np.array(order),metrics=np.array(METRICS),views=np.array(VIEWS))
    assert np.array_equal(np.load(folder/'val.npz',allow_pickle=False)['values'],val)
    files['values']=sha(folder/'val.npz')
    print('verified',J,put(folder/'checked.json',dict(m=m,assessor=sha(Path(__file__)),job=os.environ['SLURM_JOB_ID'],
          refs=proofs,files=files,primary=float(J['T1']-J['I1']))),flush=True)
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1:] == ['planted']:planted()
    else:run(*sys.argv[1:])
