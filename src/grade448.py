"""Separate process. Check the proposal, private pilot and rollout decisions before joining pending outcomes."""
from decide448 import *
from trial448 import stage,attempted,inspect,inputs as stage_inputs
from teacher448 import correct
from queryoracle import checks
from querystats import dump
from collections import Counter
GRADES=OUT/'results'
def label(y,U,F):
    return np.fromiter((correct(y,u,F[u])for u in U),int,len(U))
def evalone(b,j,t,M,Q,rank,S,r,v,c,h):
    cell=v+c+h
    types,answer=choose(b,r,c,h)
    raw=solution(b,r,c,h)
    assert stage(b,j,t,r,c,h)==Q
    assert rank['order']==fixed(rank['margin'])
    U=b.U;T=b.T
    teacher={u:win(b.t,u)for u in b.ids}
    old=label(t,U,teacher);new=label(t,U,answer)
    base=int(old.sum())
    delta=new-old
    fee=np.array([types[u]=='free'for u in U],bool)
    pairs=np.array([types[u]=='disagree'for u in U],bool)
    roles=np.array([-1 if attempted(types,j,u)is None else attempted(types,j,u)for u in U],int)
    assert ((old+new)[pairs]<=1).all()and (old[fee]==0).all()
    assert np.all(delta[~pairs&~fee]==0)
    sel=np.where(roles==0,old,np.where(roles==1,new,0))
    assert set(b.A)=={u for i,u in enumerate(U)if roles[i]==0 and old[i]}
    assert set(Q)=={u for i,u in enumerate(U)if roles[i]==1 and new[i]}
    perm={u:i for i,u in enumerate(U)}
    ix=np.asarray([perm[u]for u in rank['order']],int)
    assert set(ix)==set(np.flatnonzero(pairs&~sel.astype(bool)))
    M0=roles[ix]
    ballot=(M0==0).astype(int)-(M0==1).astype(int)
    actual=delta[ix]*(M0<0)
    n=len(ix);p=np.r_[0,np.cumsum(actual)];z=np.r_[0,np.cumsum(ballot)]
    e=z-p
    free=int(new[fee].sum())
    pilot=int(delta[(roles==1)&pairs].sum());best=int(p.max())
    oro=int(actual.clip(0).sum())
    assert int(actual.sum())==int(delta[(roles<0)&pairs].sum())
    V=label(t,T,teacher);R=label(t,T,raw);A=label(t,T,answer)
    panel='DG'+c
    candidates=np.stack([label(t,T,r['body']['fp'][l])for l in panel],1)
    assert np.all(candidates.max(1)>=R)
    meta=dict(pairs=int(pairs.sum()),teacher=base,waived=int(fee.sum()),pilot_true=pilot,
        total=len(U),attempts=sum(z!='empty'for u,z in types.items()if u in perm),
        marked_teacher=int((roles==0).sum()),marked_student=int((roles==1).sum()),
        pilot_correct=int(sel.sum()),unattempted=int(sum(roles<0)),
        remaining=int(sum(M0<0)),oracle=best,clairvoyant=oro,opt_net=pilot+free+best,
        all_gain=int(actual.sum()),rawdev=int(R.sum()),fallbackdev=int(A.sum()),teacherdev=int(V.sum()),
        coverdev=int(candidates.max(1).sum()),percall=float(candidates.mean()))
    x={cell+'_raw':R,cell+'_student':A,cell+'_teacher':V,cell+'_reach':candidates.max(1),
       cell+'_single':candidates.mean(1),cell+'_raw_teacher':R-V,cell+'_student_teacher':A-V}
    # Calls and local checks refer to raw production of each three-output panel, not the whole paired study.
    meta['tokens_in']=sum(r['body']['data'][l][u]['inp']for u in T for l in panel)
    meta['tokens_out']=sum(r['body']['data'][l][u]['out']for u in T for l in panel)
    rec=[]
    for rule,a in S.items():
        k=a['count'];gain=int(p[k]);est=int(z[k])
        assert len(ix)==a['D']and a['K']==meta['remaining']and a['votes']==est and a['free']==free
        assert a['net']==a['pilot']+free+est
        arms=roles.copy();arms[arms<0]=0
        arms[ix[:k][M0[:k]<0]]=1
        used=np.where(arms==1,new,old)
        assert np.array_equal(used[roles>=0],sel[roles>=0])
        total=int(used.sum());net=total-base
        assert net==free+pilot+gain
        assert a['net']-net==a['pilot']-pilot+e[k]
        over=int(a['pilot']-pilot+e.max())
        assert set(a['dev'])<=set(rank['tests'])
        use=set(a['dev'])
        y=np.array([A[i]if types[u]=='free'or u in use else V[i]for i,u in enumerate(T)])
        if rule=='always':assert np.array_equal(y,A)
        if not a['approve']and rule in ('flat','flat3','line','test'):assert not use and not k
        x[cell+'_'+rule]=y
        x[cell+'_'+rule+'_teacher']=y-V
        x[cell+'_'+rule+'_always']=y-A
        rec.append(dict(cell=cell,rule=rule,**meta,**{m:item for m,item in a.items()if m!='dev'},
             earned=gain,error=est-gain,service=total,net_true=net,dev_correct=int(y.sum()),dev_take=len(use),
             all_over=over,covered=int(over<=a['charge']),pending_lb_ok=int(gain>=a['bound']),
             wrong_admit=int(a['approve']and gain<=0),Kmax=int(e.max())))
    return rec,x
def check():
    z=read(LOCK)
    assert z['sources']==seals()and z['csv']==sha(OUT/'predictions.csv')
    for s,k in itertools.product(SIZES,SEEDS):
        q=z['policies'][code(s,k)]
        assert q==decisions(s,k)
        print('election',s,k,flush=True)
    return z
def grade(s,k,M):
    b,j,t=inspect(s,k);q=read2(s,k,b);ranks=read(ordered(s,k))['agents']
    assert read(source2(s,k))['source']==stage_inputs(b,s,k)
    rows=[];X={};cost=[]
    for v in ARMS:
        a=opts(s,v,k)
        r=verified(a,b,True);out=read(doc(a));stats=out['state']
        cost.append(dict(size=s,seed=k,variant=v,job=out['job'],nA=len(b.A),hours=out['seconds']/3600,
            peak=out['peak'],steps=0 if v=='F'else math.ceil(len(b.A)*a.epochs/a.batch),
            inputs=stats.get('prompt',0),targets=stats.get('completion',0),local=r['body']['calls'],
            generative_input=sum(d['cost']['input']for d in out['calls'].values()),
            generative_output=sum(d['cost']['output']for d in out['calls'].values())))
        for c,h in itertools.product('MH','SV'):
            cell=v+c+h
            res,x=evalone(b,j,t,M,q[cell],ranks[cell],M['runs'][cell],r,v,c,h)
            rows.extend(dict(size=s,seed=k,**d)for d in res);X.update(x)
            if cell==PRIMARY:
                for d in res:
                    if d['rule']in ('flat','flat3','line','always','positive'):
                        print('effect',s,k,d['rule'],*[d[l]for l in ('teacher','pairs','D','K','free','pilot_true',
                            'votes','change','earned','bound','net','netlow','net_true','dev_correct')],flush=True)
        del r
    assert np.array_equal(X['FHV_raw'],X['FHV_teacher'])and np.array_equal(X['FHV_teacher'],X['FHV_student'])
    for key in ('raw','student','reach','single','flat','always','positive','line'):
        for control in CELLS:
            X[PRIMARY+'-'+control+'_'+key]=X[PRIMARY+'_'+key]-X[control+'_'+key]
        for q0,q1 in [('DM','DH'),('MM','MH'),('FM','FH'),('MM','DM'),('MH','DH'),('DM','FM')]:
            for h in 'SV':X[q0+h+'-'+q1+h+'_'+key]=X[q0+h+'_'+key]-X[q1+h+'_'+key]
        for prefix in ('DM','MM','FM','DH','MH','FH'):
            X[prefix+'_harness_'+key]=X[prefix+'S_'+key]-X[prefix+'V_'+key]
    return rows,X,cost,[(u,b.v['work'][u]['db'])for u in b.T]
def run():
    assert not (GRADES/'complete.json').exists()
    z=check()
    GRADES.mkdir(exist_ok=True)
    rows=[];cost=[];ids=None
    for s in SIZES:
        xs=[]
        for k in SEEDS:
            R,X,C,T=grade(s,k,z['policies'][code(s,k)])
            if ids is None:ids=T
            assert ids==T
            rows+=R;cost+=C;xs.append(X)
            np.savez_compressed(GRADES/f'cases{s}_{k}.npz',**X)
        Y={g:np.mean([X[g]for X in xs],0)for g in xs[0]}
        groups=np.array([d for u,d in ids])
        dump(GRADES,'dev'+s,groups,np.ones(len(groups),bool),Y)
    csvfile(GRADES/'results.csv',rows);csvfile(GRADES/'compute.csv',cost)
    csvfile(GRADES/'tasks.csv',[dict(uid=u,db=g)for u,g in ids])
    print('complete',write(GRADES/'complete.json',dict(lock=sha(LOCK),files={f.name:sha(f)for f in GRADES.iterdir()if f.is_file()},
        grader=sha(ROOT/'src'/'grade448.py'),oracle={s:checks(s,4)for s in SIZES})),flush=True)
if __name__=='__main__':run()
