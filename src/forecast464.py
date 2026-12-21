"""Predict continuations on log-only histories and evaluate against previously archived panels."""
from archive464 import *
from learn464 import tests,logged,supervised,P,policy
import collections,time
REPS=24
def items(s,fixture=False):
    t=dest(s);snap(s)
    prefix=np.load(t/'prefix.npz')
    ids=prefix['ids']
    if not fixture:
        z=read(t/'confidence.json')
        assert z['archive']==sha(t/'archive.json')and z['digest']==sha(t/'confidence.npz')
        pred=np.load(t/'confidence.npz');assert np.array_equal(pred['ids'],ids)
        c=pred['P']
    else:
        c=np.random.default_rng(1234).random((6,len(ids),20))
    s1=np.concatenate([prefix['X'],c],axis=2)
    offline=np.load(t/'offline.npz')
    return s1,prefix['block'],prefix['db'],prefix['arms'],offline
def draw(n):
    # Same trial number always sees the same arm and the same exogenous instruction.
    return np.stack([np.random.default_rng(4640000+r).integers(3,size=n)for r in range(REPS)],axis=1)
def forecasts(x,block,hist,A,r,y,setting):
    n=len(x)
    store={};pred={};folds=sorted(set(block))
    for j in folds:
        m=block!=j if setting=='cross' else block<j
        t=block==j
        if not np.any(m):continue
        ix=np.arange(n)[m]
        assert not np.any(m&t)and (setting!='forward' or np.max(block[m])<np.min(block[t]))
        g,cut,_=logged(x[m],x[t],hist[m],A[m],r[m])
        full,oracle=supervised(x[m],x[t],y[m])
        assert set(full)<=set(g)
        cooked={'cutoff':cut,'full_cutoff':oracle}
        for key,z in {**g,**{'full_'+key:q for key,q in full.items()}}.items():
            cooked[key]=policy(z,None)
            raw=pred.setdefault(key,np.full((n,z.shape[1],2),np.nan,dtype=np.float32))
            raw[t]=z[:,:,1:]-z[:,:,:1]
        for key,z in cooked.items():
            out=store.setdefault(key,np.full((n,z.shape[1]),-1,np.int8))
            out[t]=z
    for key,arr in store.items():
        cold=block==0 if setting=='forward'else np.zeros(n,bool)
        assert np.array_equal(cold,np.all(arr==-1,axis=1))
        arr[cold]=2*(x[cold,:1]==0)
    return store,pred
def controls(x):
    v=x[:,0:1]==1
    a=np.zeros((len(v),1),np.int8)
    return dict(stop=a,same=a+1,diff=a+2,valid_same=np.where(v,0,1),valid_diff=np.where(v,0,2))
def grade(x,choices,tokens,Y):
    n=len(x);d={};rv={}
    for name,a in choices.items():
        j=np.arange(n)[:,None]
        assert np.min(a)>=0 and np.max(a)<3
        score=Y[j,a]
        used=tokens[j,a]
        u=score-P*(a>0)
        rv[name]=u.mean(0)
        for suffix,val in [('pay',u),('acc',score),('calls',1+2*(a>0)),('tokens',used),('diff',a==2),('gain',score>Y[:,:1]),('loss',score<Y[:,:1])]:
            d[name+'_'+suffix]=np.mean(val,axis=1)
    for key in choices:
        for base in ('same','diff','valid_diff','valid_same','validity','confidence','cutoff'):
            d[key+'-vs-'+base]=d[key+'_pay']-d[base+'_pay']
    return d,rv
def assess(Y,block,pred):
    rows=[]
    o=Y[:,1:]-Y[:,:1]
    for key,z in pred.items():
        valid=np.isfinite(z)
        assert np.array_equal(valid[...,0],valid[...,1])
        for k in range(2):
            v=valid[:,:,k];j=np.where(v)
            y=o[j[0],k]
            p=z[:,:,k][v]
            order=np.argsort(p,kind='stable')
            for b,w in enumerate(np.array_split(order,5)):
                rows.append(dict(model=key,continuation=k+1,bin=b,n=len(w),pred=float(p[w].mean()),obs=float(y[w].mean()),
                     positive=float((y[w]>0).mean()),negative=float((y[w]<0).mean())))
    return rows
def run(s,fixture=False):
    tests()
    start=time.time()
    X,block,db,arms,t=items(s,fixture)
    ids=np.load(dest(s)/'prefix.npz')['ids']
    hist=np.array([int(h('nuisance|'+u),16)%2 for u in ids])
    A=draw(len(db))
    alpha=[]
    assert np.array_equal(block,cluster(db))
    out=dest(s)/('test_'+os.environ['SLURM_JOB_ID'] if fixture else 'forecasts')
    out.mkdir(exist_ok=True)
    assert not (out/'complete.json').exists()
    logs={};cal=[];samples={};sums=collections.defaultdict(list);decisions=[];support=[]
    trial_cost=t['cost'].sum(-1)
    for i,v in enumerate(arms[:1]if fixture else arms):
        Y=t['Y'][i,:,:3]
        r=Y[np.arange(len(db))[:,None],A]
        x=X[i]
        assert np.isin(r,[0,1]).all()
        logs[v]=r.astype(np.int8)
        # Chronological pilot value charged on its own exposures.
        value=r-P*(A>0)
        for j in np.unique(block):
            for a in range(3):
                w=(A==a)&(block==j)[:,None]
                support.append(dict(arm=v,block=j,a=a,per_log=np.mean(w.sum(0)),min=int(w.sum(0).min()),max=int(w.sum(0).max()),
                    value=float(r[w].mean()),oracle=float(Y[block==j,a].mean()),ips=float(np.sum(w*r)*3/(np.sum(block==j)*REPS))))
        for setting in ('cross','forward'):
            move,pred=forecasts(x,block,hist,A,r,Y,setting)
            move.update(controls(x))
            for k,x1 in move.items():samples[v+'_'+setting+'_'+k]=x1
            for k,x1 in pred.items():samples[v+'_'+setting+'_pred_'+k]=x1
            for row in assess(Y,block,pred):cal.append(dict(arm=v,setting=setting,**row))
            fx,rv=grade(x,move,trial_cost[i],Y)
            fx['log_pay']=value.mean(1)
            fx['log_acc']=r.mean(1)
            sums[v[0],setting].append(fx)
            for key,u in rv.items():
                decisions.extend([dict(arm=v,setting=setting,model=key,rep=j,value=o)for j,o in enumerate(u)])
        print(s,v,round(time.time()-start,1),flush=True)
    np.savez_compressed(out/'decisions.npz',**samples)
    np.savez_compressed(out/'logs.npz',arms=A,block=block,**logs)
    for label,rows in [('calibration',cal),('replicates',decisions),('support',support)]:csvfile(out/(label+'.csv'),rows)
    for (code,setting),rows in sums.items():
        fx={k:np.where(abs(z)<1e-10,0.,z)for k in rows[0] for z in [np.mean([r[k]for r in rows],0)]}
        if fixture:continue
        g=dump(out,code+'_'+setting,db,np.ones(len(db),bool),fx)
        if setting=='forward':dump(out,code+'_warm',db,block>0,fx)
        print(s,code,setting,{k:round(100*g[k+'_pay']['mean'],3)for k in ['stop','same','diff','valid_same','valid_diff','validity','pooled','cutoff','shape','confidence','change','structural','observed','full_confidence','full_change']},flush=True)
    print('verified',write(out/'complete.json',dict(source={p.name:sha(p)for p in [Path(__file__),ROOT/'src/learn464.py',ROOT/'notes/464_model.md',
         ROOT/'notes/464_pre.md',dest(s)/'archive.json']+([]if fixture else [dest(s)/'confidence.json'])},
         fixture=fixture,data={p.name:sha(p)for p in sorted(out.iterdir())if p.is_file()})))
if __name__=='__main__':run(sys.argv[1],'fixture'in sys.argv)
