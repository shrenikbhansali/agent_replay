"""Grade frozen raw logits. All tasks, all releases, same candidate ordering on each side."""
from stats_io import *
from qa_data import DEST,ORDERS,SPLITS,records
import itertools
import gzip
import argparse

NAMES=['sft','dpo','instruct']
CHANGES=[(0,1),(1,2),(0,2)]
SIZES=['1','7']
STEPS=['s','d','']
CACHE=DEST/'scores.npz'


def get_scores(n,o,keys):
    names=['olmo'+n+s for s in STEPS]
    for i,name in enumerate(names):
        if not (list(RUNS.glob(f'qa_{name}_{o}_*/done.json'))):raise ValueError(f'missing {name} {o}')
        run,=[v.parent for v in RUNS.glob(f'qa_{name}_{o}_*/done.json')]
        status=load(run/'done.json')
        env=load(run/'environment.json')
        args=load(run/'args.json')
        src=run/'predictions.jsonl.gz'
        assert status['sha256']==digest(src) and status['replay_max']==0 and status['n']==len(keys)
        assert env['model']==load(ROOT/'env'/f'{name}.json')
        assert args=={'model':name,'order':o} and env['input_sha256']==digest(DEST/(o+'.jsonl.gz'))
        with gzip.open(src,'rt') as f:pred=[json.loads(line) for line in f]
        assert len(pred)==len(keys)
        rank=np.full((len(keys),2),-1,dtype=np.int8)
        for j,(rec,gold) in enumerate(zip(pred,keys)):
            c=gold['n']
            assert rec['uid']==gold['uid']
            p=np.array(rec['perm'])
            assert sorted(p)==list(range(c))
            if rec['n_tokens']>4096:
                assert 'ranking' not in rec
                continue
            z=np.array(rec['logits'])
            ranked=p[np.argsort(-z[p],kind='stable')]
            assert rec['ranking']==list(ranked) and rec['top']==ranked[0] and len(z)==c
            assert abs((z[ranked[0]]-z[ranked[1]])-rec['margin'])<2e-6
            rank[j]=[rec['ranking'].index(gold['gold']),rec['top']]
        hs=np.array([r['hash'] for r in pred],dtype='S64')
        if i==0:form=hs
        else:assert (hs==form).all(),'inconsistent tokenization across versions'
        perm=np.array([sum(int(v)*10**j for j,v in enumerate(r['perm'])) for r in pred])
        stats=dict(size=n,order=o,model=name,run=run.name,gpu=env['gpu'],
                   input_hash=env['input_sha256'],**status)
        yield stats,rank[:,:2],hs,perm


def grade():
    keys=list(records('keys.jsonl.gz'))
    assert digest(DEST/'keys.jsonl.gz')==load(DEST/'hashes.json')['keys.jsonl.gz']
    assert len(set(g['uid'] for g in keys))==len(keys)
    m=len(keys)
    ranks=np.full((2,2,3,m),-1,dtype=np.int8)
    choices=ranks.copy()
    stats=[]
    hashes=np.empty((2,2,3,m),dtype='S64')
    perms=np.empty((2,2,3,m),dtype=np.int32)
    for j,n in enumerate(SIZES):
        for i,o in enumerate(ORDERS):
            for l,(z,pred,h,perm) in enumerate(get_scores(n,o,keys)):
                ranks[j,i,l]=pred[:,0];choices[j,i,l]=pred[:,1]
                hashes[j,i,l]=h
                perms[j,i,l]=perm
                stats.append(z)
                print(z['run'],z['included'],'ties',z['ties'],'accuracy',np.mean(pred[:,0]==0))
    assert (perms==perms[[0],:,:1]).all()
    for size in (0,1):
        same=(hashes[size,0]==hashes[size,1])
        assert (same==(perms[size,0]==perms[size,1])).all()
        for i in range(3):
            stats[size*6+i+3].update(identical_inputs=same[i].sum(),
                         changed_on_identical=np.sum((choices[size,0,i]!=choices[size,1,i])&same[i]))
    print('same token sequences across model sizes',np.mean(hashes[0]==hashes[1]))
    write('qa_compute.csv',stats)
    d=dict(task=np.array([g['uid'].split('/')[0] for g in keys]),uid=np.array([g['uid'] for g in keys]),
           gold=np.array([g['gold'] for g in keys]),nopt=np.array([g['n'] for g in keys]),
           rank=ranks,chosen=choices,valid=np.all(ranks>=0,axis=(0,1,2)),fixed=perms[0,0,0]==perms[0,1,0])
    np.savez_compressed(CACHE,**d)
    print('cache',len(keys),digest(CACHE),'common exclusions',sum(~d['valid']))


def stream(data,selector='all'):
    s=data['rank']
    v=data['chosen']
    for t in SPLITS:
        ok=(data['task']==t)&data['valid']
        base=dict(dataset='qa',split=t,native_fixed=np.sum(ok&data['fixed']))
        for j,n in enumerate(SIZES):
            if selector not in ('all',n):continue
            for i,o in enumerate(ORDERS):
                for a,b in CHANGES:
                    k=dict(**base,size=n,order=o,change=NAMES[a]+'-to-'+NAMES[b])
                    yield k,s[j,i,[a,b]][:,ok].T,v[j,i,[a,b]][:,ok].T,ok
            for a in range(3):
                k=dict(**base,size=n,order='placebo',change=NAMES[a]+'-shuffle')
                yield k,s[j,:,a][:,ok].T,v[j,:,a][:,ok].T,ok


def tables(data):
    rows=[];transfer=[]
    for k,rank,ch,ids in stream(data):
        x,y=rank.T>0
        old,new=ch.T
        count=np.bincount(x*2+y,minlength=4)
        n=len(rank)
        assert len(set(data['uid'][ids]))==n
        rows.append(dict(**k,n=n,**dict(zip(['n00','n01','n10','n11'],count)),
              old_acc=1-x.mean(),new_acc=1-y.mean(),difference=x.mean()-y.mean(),
              newly_wrong=count[1]/n,newly_correct=count[2]/n,both_wrong=count[3]/n,
              different_wrong=np.mean(x&y&(old!=new)),top_changed=np.mean(old!=new),
              loss_given_correct=count[1]/max(1,n-x.sum()),gain_given_wrong=count[2]/max(1,x.sum()),
              order_changed=int(np.sum(~data['fixed'][ids])),
              hit=int(count[1]>=.03*n and count[1]>abs(count[1]-count[2]))))
        if k['order']=='native':
            a,b=next(z for z in CHANGES if k['change']==NAMES[z[0]]+'-to-'+NAMES[z[1]])
            u,v=data['rank'][SIZES.index(k['size']),1,[a,b]][:,ids]>0
            for name,sub in [('all',np.ones(n,dtype=bool)),('changed',~data['fixed'][ids])]:
                for f,left,right in [('newly_wrong',~x&y,~u&v),('newly_correct',x&~y,u&~v)]:
                    transfer.append(dict(**k,event=f,subset=name,n=int(sub.sum()),native=sum(sub&left),
                               shuffled=sum(sub&right),both=sum(sub&left&right),
                               overlap=(sub&left&right).sum()/max(1,(sub&left).sum()),
                               base=(sub&right).sum()/max(1,sub.sum())))
    write('qa_pairs.csv',rows)
    write('qa_transfer.csv',transfer)
    for r in rows:
        if r['order']=='native' and r['change']=='sft-to-dpo':
            print(r['split'],r['size'],r['n'],*(round(100*r[key],3) for key in ('old_acc','new_acc','newly_wrong','difference')),r['hit'])


def ordinal_stream(data,order='native',change=0):
    import missed
    a,b=CHANGES[change]
    i=ORDERS.index(order)
    for t in SPLITS:
        ok=(data['task']==t)&data['valid']&(data['nopt']>=3)
        if not np.any(ok):continue
        pair=data['rank'][:,i,[a,b]][:,:,ok].transpose(0,2,1).clip(0,2)
        assert pair.shape==(2,int(ok.sum()),2)
        p=np.eye(3)[pair[0]]
        key=dict(dataset='qa',model='olmo7',seed=101,split=t,change=NAMES[a]+'-to-'+NAMES[b],order=order)
        yield from missed.make(key,p,pair[1],1)


if __name__=='__main__':
    grade()
    with np.load(CACHE) as x:tables(dict(x))
