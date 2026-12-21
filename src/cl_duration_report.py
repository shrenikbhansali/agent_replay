"""Audit every input hash. Evaluate independent agents, paired outcomes and hard-interface limits."""
from cl_alias_eval import *
from cl_delta_report import save,grouped,DEST
from itertools import product
from functools import lru_cache
import csv,argparse
PICKS=['direct','rot','two','cad',*CALLS]
def path(m,s,h,k,c=None):
    c=cycles if c is None else c
    if c>1:
        f,=ROOT.glob(f'runs/duration_{m}_{s}_{h}_{c}_{k}_*/complete.json')
        return f.parent
    f,=ROOT.glob(f'runs/{pilot(s,h,k)}_{m}_*/complete.json')
    return f.parent
@lru_cache(None)
def checks():
    return {(int(r['seed']),int(r['h']),r['k']):r for r in csv.DictReader(open(POOL/'proof.csv'))}
@lru_cache(None)
def test_fps(s):
    return {g+'_'+p:fp(testset(s,g,p))for g,p in product(('A','B'),('active','fallback'))}
def read(m,s,h,k):
    p=path(m,s,h,k)
    x=load(p/'complete.json')
    assert (m,s,h,k)==tuple(x[u]for u in ('model','seed','convention','stage'))
    assert x['source']==SOURCE and x['proof']==sha(POOL/'proof.csv')
    q=checks()[s,h,k]
    assert all(sha(p/'code'/r)==v for r,v in load(p/'hashes.json').items())
    assert sha(p/'adapter'/'adapter_model.safetensors')==x['adapter']
    assert x['train']['fp']==q['fp']==fp(history(s,h,k))
    n=W if k==WARM else T
    assert x['counts']['steps']==n and x['train']['rows']==W*B
    assert x['counts']['train']==x['train']['tokens']
    assert x['cycles']==cycles
    prev=cycles-1 if k==WARM else cycles
    a=path(m,s,h,WARM,prev)
    parent=load(a/'complete.json')
    assert parent.get('cycles',1)==prev and parent['adapter']==sha(a/'adapter/adapter_model.safetensors')
    assert load(a/'hashes.json').items()<=load(p/'hashes.json').items()
    assert a.name==x['parent']and sha(a/'complete.json')==x['parent_sha']
    if k!=WARM:
        assert all(q['fp']==checks()[s,i,k]['fp']for i in HIST)
    assert all(q['no_target']==checks()[s,i,k]['no_target']for i in HIST)
    assert sha(p/'curve.npy')==x['curve']
    t=np.load(p/'curve.npy',allow_pickle=False)
    assert np.isfinite(t).all()and t.shape==(n,2)
    assert x['scores']==sha(p/'scores.npz')
    with np.load(p/'scores.npz')as a:log=dict(a)
    proofs=test_fps(s)
    assert set(proofs)==set(log)==set(x['eval'])
    for key,data in x['eval'].items():
        assert q[key]==data['fp']==proofs[key]
        assert log[key].shape==(H,V if 'active'in key else 3,3)and np.isfinite(log[key]).all()
    spent=sum(rec['tokens']for rec in x['eval'].values())
    assert 0<x['counts']['eval']-spent<128*64
    cost=dict(model=m,seed=s,h=h,stage=k,path=p.name,seconds=x['total_s'],train_s=x['train_s'],peak=x['peak_mib'],
            eval_read=spent,last_loss=t[-64:,0].mean(),**x['counts'])
    return log,cost
def evaluation(s,h,c,k,log,warm):
    z=log[c+'_active'];f=log[c+'_fallback']
    # Inference uses a single history and the public table order. No target alignment across runs.
    w=score(z)
    out=execute(z,f,w)
    a=warm[c+'_active']
    prior=score(a)
    out.update(frozen=a.argmax(2),frozen_inv3=TABLE.T[prior['inv3'].argmax(1)],store=TABLE.T[prior['vote81'].argmax(1)])
    col,y=expected(s,h,c,k)
    # The true historical store is a perfect source baseline. The 'store' above only archives warm decisions.
    t=measure(out,w,z,f,col,y)
    t['oracle_J']=t['ordinary']
    t['oracle_F']=np.ones(H,bool)
    t['initial_success_current_failure']=t['frozen_F']&~t['direct_F']
    t['initial_success_stale']=t['frozen_F']&t['stale']
    t['initial_success_stale_recovered']=t['initial_success_stale']&t['inv3_F']
    t['inv3_adv_rot']=t['inv3_F'].astype(float)-t['rot_F']
    t['inv3_adv_hard']=t['inv3_F'].astype(float)-t['hard3_F']
    t['inv3_adv_vote']=t['inv3_F'].astype(float)-t['vote81_F']
    t['inv3_adv_original']=t['inv3_F'].astype(float)-t['direct_F']
    return t,dict(active=out['direct'],fallback=f.argmax(-1),col=col,y=y,scores=w)
def signatures(ctx,raw,ready,panel):
    ans=np.stack([u['active']for u in raw],0)
    f=np.stack([u['fallback']for u in raw],0)
    truth=np.stack([u['col']for u in raw],0)
    y=np.stack([u['y']for u in raw],0)
    assert (y[0]==y).all()and (np.sort(truth,axis=0)==np.arange(4)[:,None]).all()
    oral=(ans==y[...,None]).all(-1)
    constant=oral.all(0)
    assert np.array_equal(constant,ready['all_stale'].astype(bool))
    scorebook={k:np.stack([u['scores'][k]for u in raw],0)for k in ('inv3','inv9','prob3','hard3','vote81','fit81')}
    for k,s in scorebook.items():
        if constant.any()and k in ('hard3','vote81'):
            choice=(s[:,constant].argmax(2)==truth[:,constant])
            assert np.all(choice.sum(0)==1)
    for kind,seen in [('hard3',ans[:,:,INDEX3]),('hard9',ans[:,:,INDEX9]),('hard81',ans),('hard84',np.concatenate([ans,f],-1))]:
        for code,z in scorebook.items():
            b=bound(seen,truth,z)
            for part,mask in [('all',np.ones(H,bool)),('all_stale',constant),('initial_all_stale',ready['all_initial_success_stale'].astype(bool))]:
                if not mask.any():continue
                chosen={k:x[:,mask]for k,x in b.items()}
                stats=report(chosen)
                panel.append(dict(**ctx,kind=kind,code=code,subset=part,requests=int(mask.sum()),**stats))
                if kind=='hard81'and part!='all':
                    assert stats['upper']==.25 and stats['residual']==2.
                if code=='inv3'and part=='all':
                    ready['cap_'+kind]=b['cap'].mean(0)
                    ready['entropy_'+kind]=b['uncertainty'].mean(0)
                    ready['inv3_minus_'+kind]=b['raw'].mean(0)-b['cap'].mean(0)
                    ready['ambig_'+kind]=(b['size']>1).mean(0)
def summarize(ctx,views,panel,details,info,support):
    allrows=[a for a,b in views]
    z=[b for a,b in views]
    rows={k:np.stack([a[k]for a in allrows])for k in allrows[0]}
    ready={'avg_'+k:t.mean(0)for k,t in rows.items()}
    for k,t in rows.items():
        if t.dtype==bool:
            ready['all_'+k]=t.all(0).astype(float)
    c=ctx['cohort']
    if c=='B':signatures(ctx,z,ready,panel)
    for i,x in enumerate(group(ctx['seed'],c)):
        details.append(dict(**ctx,j=x['j'],group=x['g'],intent=x['intent'],**{k:v[i]for k,v in ready.items()}))
    for h in HIST:
        for i,u in enumerate(group(ctx['seed'],c)):
            info.append(dict(**ctx,h=h,j=u['j'],group=u['g'],y=z[h]['y'][i],target=z[h]['col'][i],
                          **{k:int(np.argmax(w[i]))for k,w in z[h]['scores'].items()},
                          **{k:float(t[h,i])for k,t in rows.items()}))
    for label,mask in [('all',np.ones(H,bool)),('all_stale',ready['all_stale']>0),
                 ('all_initial_success',ready['all_frozen_F']>0),('initial_all_stale',ready['all_initial_success_stale']>0)]:
        if not mask.any():continue
        support.append(dict(**ctx,subset=label,n=int(mask.sum()),fraction=mask.mean(),
                **{k:float(v[mask].mean())for k,v in ready.items()}))

def collect(m,methods,seeds,label):
    assert methods[0]==WARM
    dest=DEST/f'duration_{m}_{cycles}{label}'
    costs=[];details={c:[]for c in ('A','B')};panel=[];byagent=[];support={c:[]for c in details}
    for s in seeds:
        warm={}
        for k in methods:
            stages={c:[] for c in details}
            for h in HIST:
                log,t=read(m,s,h,k)
                costs.append(t)
                if k==WARM:warm[h]=log
                for c in stages:stages[c].append(evaluation(s,h,c,k,log,warm[h]))
            for c,views in stages.items():
                ctx=dict(model=m,seed=s,cohort=c,stage=k)
                summarize(ctx,views,panel,details[c],byagent,support[c])
                x=support[c][-1]
                x,=[u for u in support[c]if u['seed']==s and u['stage']==k and u['subset']=='all']
                print('verified',s,k,c,*[round(100*x[u],2)for u in ('avg_ordinary','avg_direct_F','avg_inv3_F','all_inv3_F','avg_hard3_F','avg_rot_F','avg_stale','all_stale')],flush=True)
    save(dest/'cost.csv',costs)
    save(dest/'agent.csv',byagent)
    for c in details:
        save(dest/f'details_{c}.csv',details[c])
        split=support[c]
        save(dest/f'splits_{c}.csv',split)
        cols=['model','cohort','stage','subset']
        keys=list(split[0])[5:]
        avg=list(grouped(split,cols,keys,True))
        save(dest/f'rates_{c}.csv',avg)
        full=[u for u in split if u['subset']=='all']
        pairs=[]
        for s in seeds:
            for k in methods:
                a,=[u for u in full if u['stage']==k and u['seed']==s]
                for base in methods:
                    b,=[u for u in full if u['stage']==base and u['seed']==s]
                    pairs.append(dict(model=m,cohort=c,seed=s,stage=k,base=base,
                                      **{t:a[t]-b[t]for t in keys}))
        save(dest/f'paired_{c}.csv',pairs)
        save(dest/f'effects_{c}.csv',list(grouped(pairs,['model','cohort','stage','base'],keys,True)))
    save(dest/'signatures.csv',panel)
    sig=list(grouped(panel,['model','cohort','stage','kind','code','subset'],list(panel[0])[7:],True))
    save(dest/'signature_means.csv',sig)
    for r in sig:
        if r['code']=='inv3'and r['kind']=='hard81':print('bound',r['stage'],r['subset'],r['n_runs'],round(r['requests'],2),
           *(round(r[k],4)for k in ('upper','accuracy','residual','public_bound','narrow_bound')))
    print('verified',len(costs),'histories',len(byagent),'requests',len(byagent)*84,'decisions',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',default='olmo1',nargs='?')
    p.add_argument('cycles',type=int,choices=(2,3))
    p.add_argument('--seeds',type=int,choices=SEEDS,nargs='+',default=SEEDS)
    p.add_argument('--label',default='')
    a=p.parse_args()
    cycles=a.cycles
    if not a.label:assert a.seeds==SEEDS
    collect(a.model,(WARM,'other'),a.seeds,a.label)
