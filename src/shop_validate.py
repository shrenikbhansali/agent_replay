"""310 | Independent call-ledger reconstruction on stored raw logits. No development rewards."""
import os
os.environ['OPENBLAS_CORETYPE']='HASWELL'
from shop_train import *
from shop_action import publication,traces
def verify_static(job):
    a,=[p for p in (ROOT/'runs').glob('fork310_*_'+str(job))if(p/'done.json').is_file()]
    h=read(a/'hashes.json')
    for p in ingredients():
        assert h[p.name]==sha(a/'code'/p.name)==sha(p)
    args=SimpleNamespace(**read(a/'args.json'))
    info=read(a/'done.json')
    assert info['name']==name(args)and a.name==name(args)+'_'+str(job)
    assert info['split']==sha(lists())
    if info['adapter'] is not None:
        assert info['adapter']==sha(a/'adapter'/'adapter_model.safetensors')
    assert (info['adapter']is None)==(args.policy=='off')
    return a,args,info
def same(d,file,digest,values=None):
    p=d/(file+'.json')
    assert digest==sha(p),file
    rec=read(p)
    if values is not None:assert neat(values)==rec,file
    return rec
def state(d,key,rec,s):
    recorded=same(d,key,rec)
    now=neat(s.save())
    max_gap=0.
    for mode in MODES:
        x,y=recorded[mode],now[mode]
        assert x['uids']==y['uids']and x['cal']==y['cal']
        for k in ('code','mem'):max_gap=max(max_gap,float(np.max(np.abs(np.array(x[k])-y[k]))))
        assert x['stats']['rel']<.0004 and y['stats']['rel']<.0004
    assert max_gap<.001,(key,max_gap)
    return max_gap
def replay(job):
    t=time.monotonic()
    d,a,info=verify_static(job)
    w=Browser('train')
    assert info['train']==w.sigs
    groups=split(w,a.pool,a.n)
    params=terms(a)
    values=[same(d,'cache'+str(i),v['table'])for i,v in enumerate(info['scores'])]
    cache=[Cache(lambda prompts,v=u:[v[p]for p in prompts])for u in values]
    if a.size=='0':assert all(x==0. for z in values for x in z.values())
    cursor=0;cur=cache[0]
    current=None;archive=[]
    adv=0.;grad=0;calls=0;examples=0;seen=0
    with simulator()as verify:
        for i,group in enumerate(groups):
            k='b'+str(i)+'_';z=info['states'][i]
            assert read(d/(k+'record.json'))==z and z['ids']==group
            collect=lex(w)if i==0 else current.point(w,cur,'full')
            action,menus=propose(w,group,collect,a.seed)
            same(d,k+'actions',z['actions'],action)
            rewards=play(action,verify)
            same(d,k+'returns',z['returns'],rewards)
            new=teach(action,menus,rewards,only=a.only)
            same(d,k+'new',z['new'],[row.pack()for row in new])
            archive.extend(new)
            assert len(archive)==z['archive']
            assert z['stats']==neat(progress(action,rewards,new))
            calls+=z['stats']['calls'];examples+=sum(len(b.rejected)for b in new)
            channels=shapes(w,archive)
            method=strategy(a)if a.policy!='off'else deploy(a)
            pre=refit(params,channels,cur,*method)
            adv=max(adv,state(d,k+'pre',z['pre'],pre))
            plan=same(d,k+'plan',z['plan'])
            v=choose(a,pre,i)
            assert v['samples']==plan['samples']
            for m,sel in v['selectors'].items():
                x=plan['selectors'][m]
                gap=float(np.max(np.abs(np.array(sel['cdf'])-x['cdf'])))
                assert gap<.001 and x['anchor']==sel['anchor']
            for row in plan['samples']:
                ix=np.searchsorted(plan['selectors'][row['mode']]['cdf'],row['draws'],side='right')
                assert ix.tolist()==row['index']
                assert len(batch(pre,row))==2*a.pairs
            loss=np.array(same(d,k+'loss',z['loss']))
            assert len(loss)==len(plan['samples'])and np.isfinite(loss).all()
            if len(loss):
                assert loss.shape==(a.steps,2)and np.mean(loss[:,1]>0)>.8
                grad+=len(loss);cursor+=1;cur=cache[cursor]
            current=refit(params,channels,cur,*deploy(a))if len(loss)or method!=deploy(a)else pre
            adv=max(adv,state(d,k+'post',z['post'],current))
            assert grad==z['counts']['steps']
            print('replayed',info['name'],i,grad,adv,calls,examples,round(time.monotonic()-t,2),flush=True)
    assert cursor+1==len(cache)
    if not a.noissue:
        v=Browser('dev')
        for arm in a.variants:
            tag=name(a)+'_'+arm
            assert sha(publication(tag))==info['dev'][tag]
            assert sha(traces(tag))==read(publication(tag))['trace']
            assert current.issue(v,cur,arm)==read(traces(tag))
    n_calls=0
    for c,v,h in zip(cache,values,info['scores']):
        assert c.raw==v
        assert len(c.stats)==len(h['stats'])
        for i,j in zip(c.stats,h['stats']):
            assert all(i[k]==j[k]for k in ('reason','charged','miss'))
        n_calls+=len(c.raw)
    assert info['counts']['steps']==grad
    digest=write(d/'confirmed.json',dict(job=str(job),run=sha(d/'done.json'),validator=sha(Path(__file__)),
               calls=calls,pairs=examples,gap=adv,steps=grad,prompts=n_calls))
    print('validated',d.name,digest,calls,examples,adv,n_calls,round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    for job in sys.argv[1:]:replay(job)
