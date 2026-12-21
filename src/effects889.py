"""Score paired interactive outcomes. Resample tasks within each domain with all displays and orders intact."""
import sqlite3,os,sys,csv,collections,itertools,math
import numpy as np
import interactive888 as play
from interactive888 import ROOT,Path,hx,sha,put,load,fit,cfg,DOM,ORDERS,ARMS,VIEWS
import audit538 as anchor
from audit538 import sheet,write
OUT=ROOT/'results/program/889'
NAMES=('win','reward','area','at5','at10','at15','ended','steps','native','invalid','no_change','stuck','tokens','decode',
       'padded','potential','agree','hints','followed','reduced')
assert ARMS=='RXY'and VIEWS=='DFRL'
def layout(m,s):
    return ['DF','RL']if m=='olmo7'and s in 'HS'else['DFRL']
def checkgroups(m,orders):
    need=[play.dest(cfg(m,o,v),s,p)/'checked.json'for o in orders for v in ARMS for s in DOM for p in layout(m,s)]
    assert len(need)==len(set(need))
    incomplete=[x for x in need if not x.is_file()]
    if incomplete:raise ValueError(('missing',len(incomplete),str(incomplete[0])))
    return {str(p.relative_to(ROOT)):sha(p)for p in need}
META=('case','mission','initial','family','room','new','unseen_success')
def controls(m,domain,frame):
    pilots=[('controller','fixed','N','0','T'),('practice',m,'U','1','P')]
    if m=='olmo7':pilots.append(('base',m,'F','1','P'))
    history=[];panels=[]
    for name,size,h,d,t in pilots:
        _,rows,ref=anchor.runfile(domain,size,h,d,t)
        assert [[q[k]for k in META]for q in rows]==frame
        vals=np.array([[float(r[n])for n in ('win','reward','steps','tokens')]for r in rows])
        panels.append(dict(model=m,domain=domain,system=name,size=size,n=len(rows),wins=int(vals[:,0].sum()),
                           **dict(zip(('win','reward','steps','tokens'),vals.mean(0),strict=True))))
        history.append(ref)
    return panels,history
def collect(m,orders):
    pre=checkgroups(m,orders)
    myproof=load(play.OUT/'fixture.json')
    assert myproof['code']==sha(Path(play.__file__))
    refs={};tables={};pilot=[];receipts={}
    for s,d in DOM.items():
        frame=None;units={};meta=None
        for o,v in itertools.product(orders,ARMS):
            a=cfg(m,o,v);sig,_=play.inputs(a,s);refs[o+v]=sig['check']
            for part in layout(m,s):
                f,g,key=play.access(a,s,part,sig)
                assert key==pre[str((f.parent/'checked.json').relative_to(ROOT))]
                allrows=sheet(f);assert len(allrows)==anchor.NAMES[d]*len(part)
                for mode in part:
                    rows=[z for z in allrows if z['mode']==mode]
                    rr=[[q[k]for k in META]for q in rows]
                    assert len(set(x[0]for x in rr))==len(rr)==anchor.NAMES[d]
                    if frame is None:frame=rr;meta=rows
                    assert rr==frame and hx([x[:3]for x in rr])==g['frame']
                    for r in rows:
                        assert int(r['steps'])==int(r['attempts'])==int(r['calls'])and int(r['automated'])==0
                        assert 0<=int(r['agree'])<=int(r['potential'])<=int(r['steps'])
                        assert int(r['hints'])==int(r['potential'])*(mode in 'FL')
                        assert int(r['followed'])==int(r['agree'])*(mode in 'FL')
                        assert 0<=int(r['win'])<=1 and 0<=float(r['reward'])<=1
                        assert int(r['win'])==int(float(r['reward'])==1 if s=='S'else float(r['reward'])>0)
                    units[o,v,mode]=np.array([[float(x[k])for k in NAMES]for x in rows])
        values=np.array([[[units[o,v,z]for z in VIEWS]for v in ARMS]for o in orders]).transpose(3,0,1,2,4)
        assert np.isfinite(values).all()
        clusters,novel=anchor.membership(d,meta)
        baselines,old=controls(m,d,frame);pilot.extend(baselines);receipts[d]=old
        tables[s]=values,clusters,novel
        print('audited',m,d,values.shape,len(set(clusters)),novel.sum(),flush=True)
    assert pre==checkgroups(m,orders)
    return tables,pilot,dict(groups=pre,fits=refs,prior=receipts,fixture=sha(play.OUT/'fixture.json'))
def weights(groups,seed):
    # With clusters of different sizes the denominator is the number of
    # episodes in that resample. Include the unresampled estimate as row zero.
    lab,indices=np.unique(groups,return_inverse=True);n=len(lab)
    rng=np.random.default_rng(seed);w=np.ones((10001,n))
    w[1:]=rng.multinomial(n,np.full(n,1/n),10000)
    u=w[:,indices]
    return u/u.sum(1,keepdims=True)
def reduce_data(a,w):
    # game, order, trajectory, display, metric
    return (w@a.reshape(len(a),-1)).reshape((len(w),)+a.shape[1:])
def quantities(z,sign):
    # draws, orders, histories, views, metrics. Every fit gets both views
    # from a pairing. X's positive pairing is for the last domain.
    r,x,y=z[:,:,0],z[:,:,1],z[:,:,2]
    assert len(sign)==x.shape[1]and np.all(abs(sign)==1)
    choose=(np.array([1,-1,-1,1])[None,None,:,None]*sign[None,:,None,None])>0
    familiar=np.where(choose,x,y).mean(axis=2)
    other=np.where(choose,y,x).mean(axis=2)
    xr=x.mean(2);yr=y.mean(2)
    agree=xr*.5+yr*.5
    assert np.allclose((familiar+other)/2,agree)
    return dict(familiar=familiar,conflict=other,gap=familiar-other,fixed=agree,random=r.mean(2),
           random_gain=r.mean(2)-agree,matched_gain=familiar-r.mean(2),X=xr,Y=yr,
           x_match=np.where(choose,x,0).sum(2)/2,x_conflict=np.where(choose,0,x).sum(2)/2,
           y_match=np.where(choose,0,y).sum(2)/2,y_conflict=np.where(choose,y,0).sum(2)/2)
def floor(z):
    r,x,y=z[:,:,0],z[:,:,1],z[:,:,2]
    s={}
    for name,op in [('worst',np.min),('best',np.max)]:
        change=(op(x,2)+op(y,2))/2;random=op(r,2)
        s['fixed_'+name]=change
        s['random_'+name]=random
        s['random_minus_fixed_'+name]=random-change
    return s
def analyze(m,orders,tables):
    rpt=collections.defaultdict(list);units=[]
    def interval(label,mode,subset,n,g,values):
        for effect,sims in values.items():
            mu=sims.mean(1)
            assert np.isfinite(mu).all()
            lo,hi=np.quantile(mu[1:],[.025,.975],axis=0)
            for j,k in enumerate(NAMES):
                if subset!='all'and k not in ('win','reward','steps','invalid'):continue
                if ('worst'in effect or 'best'in effect)and k not in ('win','reward','area','at15'):continue
                rpt['effects'].append(dict(model=m,panel=label,draw=mode,subset=subset,n=n,clusters=g,contrast=effect,
                                           metric=k,value=mu[0,j],lo=lo[j],hi=hi[j]))
    for subset,mode in [('all','cluster'),('novel','cluster'),('all','episode')]:
        aggregate=[];sum_domain=[];sizes=[];group_counts=[];bypos=collections.defaultdict(list)
        for ix,(s,d)in enumerate(DOM.items()):
            a,g,novel=tables[s]
            mask=novel if subset=='novel'else np.ones(len(a),bool)
            if not mask.any():continue
            n=int(mask.sum());groups=g[mask]if mode=='cluster'else np.arange(n)
            signs=np.array([1 if o[-1]==s else -1 for o in orders])
            w=weights(groups,11886+ix)
            if subset=='all'and mode=='cluster':
                for i,t in enumerate(orders):
                    for j,b in enumerate(ARMS):
                        for k,h in enumerate(VIEWS):
                            data=a[:,i,j,k]
                            rpt['levels'].append(dict(model=m,domain=d,order=t,position=1+t.index(s),history=b,
                              view=h,n=n,wins=int(data[:,0].sum()),**dict(zip(NAMES,data.mean(0),strict=True))))
            z=reduce_data(a[mask],w)
            q=quantities(z,signs);fl=floor(z)
            fl['match_minus_best']=q['familiar']-fl['fixed_best']
            interval(d,mode,subset,n,len(set(groups)),dict(**q,**fl))
            if subset=='all'and mode=='cluster':
                direct=quantities(a,signs)
                for j,o in enumerate(orders):
                    for name,t in q.items():
                        assert np.allclose(direct[name][:,j].mean(0),t[0,j])
                        rpt['positions'].append(dict(model=m,domain=d,order=o,position=1+o.index(s),n=n,contrast=name,
                            **dict(zip(NAMES,t[0,j],strict=True))))
                    for idx,tag in enumerate(g):
                        units.append(dict(model=m,domain=d,order=o,position=1+o.index(s),case=idx,cluster=hx(str(tag)),
                                          novel=int(novel[idx]),**{k:h[idx,j,0]for k,h in direct.items()}))
                for i,o in enumerate(orders):bypos[o.index(s)].append({k:b[:,i:i+1]for k,b in q.items()})
            aggregate.append(q);sum_domain.append(z);sizes.append(n);group_counts.append(len(set(groups)))
        if len(aggregate)==len(DOM):
            def pool(u):
                return {k:np.mean([b[k]for b in u],axis=0)for k in u[0]}
            total=pool(aggregate)
            # A fixed display per fit is chosen after equal averaging over
            # domains. It cannot be varied by domain, episode or answer.
            bounds=floor(np.mean(sum_domain,axis=0))
            bounds['match_minus_best']=total['familiar']-bounds['fixed_best']
            interval('all',mode,subset,sum(sizes),sum(group_counts),dict(**total,**bounds))
            if bypos:
                for k,zs in bypos.items():
                    assert len(zs)==len(orders)
                    info=(sum(sizes),sum(group_counts))if len(orders)==3 else (len(tables[orders[0][k]][0]),len(set(tables[orders[0][k]][1])))
                    interval('position'+str(k+1),mode,subset,*info,pool(zs))
    rpt['episodes']=units
    return rpt

def verify(m,tables,rpt,expected=None):
    # Loop over successful, positively or negatively paired episodes without
    # broadcasting. Check the signs and the per-domain weights independently.
    def entry(k,d='all'):
        q=[r for r in rpt['effects']if r['panel']==d and r['subset']=='all'and r['draw']=='cluster'
           and r['metric']=='win'and r['contrast']==k]
        assert len(q)==1
        return q[0]
    avg=0
    for s,d in DOM.items():
        rows=[r for r in rpt['levels']if r['domain']==d and r['history']!='R']
        assert rows
        benefit=[]
        for r in rows:
            active=r['position']==3
            allied=(r['view']in 'DL')==(active==(r['history']=='X'))
            benefit.append((1 if allied else -1)*r['wins']/r['n'])
        delta=2*np.mean(benefit)
        assert abs(delta-entry('gap',d)['value'])<1e-10
        avg+=delta/3
    primary=entry('gap')
    assert abs(avg-primary['value'])<1e-10
    if expected is not None:
        assert np.allclose([primary[k]for k in ('value','lo','hi')],expected)
    return primary
def synthetic():
    # Opposite endpoint effects on identical tasks. Because which domain gets
    # which sign changes with order, choosing a single global display per fit
    # can do no better than 2/3 even when a domain-specific policy is perfect.
    system={}
    for j,s in enumerate(DOM):
        n=7+j
        labels=np.array([int(i>2)for i in range(n)])
        a=np.zeros((n,3,3,4,len(NAMES)))
        for t,o in enumerate(ORDERS):
            for i,u in enumerate(ARMS):
                for k,v in enumerate(VIEWS):
                    a[:,t,i,k,0]=int((v in 'DL')==((u=='X')==(o[-1]==s)))if u!='R'else int(v in 'DF')
        a[...,1]=a[...,0]
        system[s]=a,labels,np.ones(n,dtype=bool)
    w=weights([0,0,1],31885)
    assert np.allclose(w.sum(1),1)and np.allclose(w[0],1/3)
    assert len(np.unique(w[:,0]))==3 and np.isclose(w[:,0].max(),.5)and w[:,0].min()==0
    out=analyze('planted',ORDERS,system)
    verify('sim',system,out,1.)
    for r in out['effects']:
        if r['panel']=='all'and r['metric']=='win':
            test=dict(fixed_best=2/3,random_best=1,random_gain=0,match_minus_best=1/3,gap=1,conflict=0,
                      random_worst=0,fixed_worst=1/3,random_minus_fixed_worst=-1/3)
            if r['contrast']in test:assert np.allclose([r['value'],r['lo'],r['hi']],test[r['contrast']])
    # Check compatibility with the verified historical controls and metadata.
    for d in DOM.values():
        _,rows,_=anchor.runfile(d,'fixed','N','0','T')
        frame=[[r[k]for k in META]for r in rows]
        g,z=anchor.membership(d,rows)
        for m in render_sizes():
            pilots,refs=controls(m,d,frame)
            print('reference',d,m,len(set(g)),z.sum(),[(t['system'],t['wins'])for t in pilots],flush=True)
    print('passed',sha(Path(__file__)),flush=True)
def render_sizes():return fit.render.SIZES
def run(m,code):
    assert m in render_sizes()and code in ('H','G','S','HGS')
    orders=tuple(o for o in ORDERS if o[0]in code)
    tables,old,verify_inputs=collect(m,orders)
    out=analyze(m,orders,tables)
    primary=verify(m,tables,out);out['controls']=old
    folder=OUT/m/code;folder.mkdir(exist_ok=False,parents=True)
    files={k:write(folder/(k+'.csv'),v)for k,v in out.items()}
    print('verified',primary,put(folder/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],root=verify_inputs,files=files,
        m=m,orders=orders,primary=primary,code=sha(Path(__file__)),anchor=sha(Path(anchor.__file__)))),flush=True)
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1:]==['test']:synthetic()
    else:run(*sys.argv[1:])
