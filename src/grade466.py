"""Frozen choices from the first instance, evaluated on all 32 states and both sides of each contrast."""
from seal466 import *
from grade461 import analyze,clean,ids2,pairs,mean,diff
from check465 import sig
from world465 import WORLDS,REF,PUB,h
from querystats import csvfile,dump
from draftexec import finger
import numpy as np,collections,itertools,json
def assess(doc,gen,exe,keys,ref):
    # Exact multiset comparison. No normalization of aliases, values or SQL beyond the frozen parser.
    ids=doc['ids'];I={u:i for i,u in enumerate(ids)}
    info={};n=0;miss=Counter()
    shape=(len(keys),len(ids))
    cases=np.zeros(shape,np.int16);executed=cases.copy();R=np.zeros(shape,np.int8)
    G={k:{}for k in keys}
    for d in EVAL:
        part,queries=requests(d,doc,gen)
        Q={q:j for j,q in enumerate(queries)}
        S=[];success=[]
        for b in range(WORLDS):
            a=solve_world(d,b,queries)
            S.append([a[q][1][1]if a[q][1]else None for q in queries])
            if not b:
                assert all(json.dumps(exe[u][k])==json.dumps(a[gen[k][u]['sql']]) for k in keys for u in part)
            miss.update(a[q][0][0]for q in queries)
        S=list(zip(*S))
        n+=WORLDS*sum(q is not None for q in queries)
        for u in part:
            z=ref[u]
            assert z['db']==d.entity and len(z['truth'])==WORLDS and z['truth']!=z['foil']
            assert z['worlds']==[h(json.dumps(world(d,w))) for w in range(WORLDS)]
            i=I[u]
            for a,k in enumerate(keys):
                seq=S[Q[gen[k][u]['sql']]]
                good=next((j for j,z1 in enumerate(seq)if z1 is None),WORLDS)
                found=next((j for j,z1 in enumerate(seq)if z1!=z['truth'][j]),WORLDS)
                assert found<=good
                executed[a,i]=good
                cases[a,i]=found
                R[a,i]=int(list(seq)==z['foil'])
                G[k][u]=None if good<WORLDS else h(''.join(seq))
        print(d.entity,len(part),len(queries),n,flush=True)
    F=ids2([[G[k][u] for u in ids]for k in keys])
    assert not np.any((cases==WORLDS)&R.astype(bool)) and np.array_equal(F>=0,executed==WORLDS)
    return dict(strict=F,foil=R,pass_count=cases,run_count=executed),dict(executions=n,status=miss)
def subset(arr,p):
    return np.array(arr)[p]
def more(keys,X,Y,G,F,R,ix):
    y=Y[keys].astype(bool);a=G[keys]
    chosen=vcalc(X['fp'][keys])
    n=np.arange(len(chosen))
    z=np.where(chosen>=0,y[chosen,n],False)
    S=np.where(chosen>=0,a[chosen,n],-1)
    rr=R[keys].astype(bool)
    wr=(a>=0)&~y
    def repeat(flag,agree=True):
        return np.stack([flag[k]&flag[l]&((a[k]==a[l])if agree else True)for k,l in pairs]).mean(0)
    base,para,flip=ix
    def agree(i,j):return (S[i]>=0)&(S[j]>=0)&(S[i]==S[j])
    def lift(v):
        t=np.zeros(len(n),float)
        t[ix]=v[None,:]
        return t
    weak=F[keys]
    return dict(any32=(a>=0).any(0),nvalid32=(a>=0).sum(0),reversal=rr.mean(0),wrong=wr.mean(0),
        equal32=repeat(a>=0),both_wrong=repeat(wr,False),repeat_wrong=repeat(wr),repeat_foil=repeat(rr),
        repeat_foil_any=(rr.sum(0)>=2),foil_vote=np.where(chosen>=0,rr[chosen,n],False),
        spurious=(weak&~y).mean(0),all_valid32=(a>=0).all(0),
        base=lift(z[base]),paraphrase=lift(z[para]),contrast=lift(z[flip]),
        pair_ok=lift(z[base]&z[flip]),para_ok=lift(z[base]&z[para]),all3=lift(z[base]&z[para]&z[flip]),
        para_agree=lift(agree(base,para)),contrast_same=lift(agree(base,flip)),
        contrast_changed=lift((S[base]>=0)&(S[flip]>=0)&(S[base]!=S[flip])),
        switch_loss=lift(z[base]&~z[para]),switch_gain=lift(~z[base]&z[para]))
def detail(arms,idx,X,Y,ext,ix):
    group=collections.defaultdict(list)
    def add(code,z):
        for k,v in z.items():group[code+'_'+k].append(v)
    for (k,l),by in arms.items():
        if k!=l:continue
        both={}
        for v in 'DM':
            V=both[v]={}
            for tag,rows in by[v+v].items():
                L=[more([idx[t]for t in row],X,Y,ext['strict'],ext['pass_count']>=1,ext['foil'],ix)for row in rows]
                V[tag]=mean(L)
                add(v+'_'+tag,V[tag])
            V['gap']=diff(V['split'],V['shared'])
            add(v+'_gap',V['gap'])
        for tag in ('split','shared','gap'):
            add('I' if tag=='gap'else 'M-D_'+tag,diff(both['M'][tag],both['D'][tag]))
    return {k:clean(np.mean(z,axis=0))for k,z in group.items()}
def ratios(fx,labels):
    keys=['D_shared','D_split','M_shared','M_split']
    labels,index=np.unique(labels,return_inverse=True)
    A=np.eye(len(labels))[index]
    draws=np.random.default_rng(466).multinomial(len(labels),np.ones(len(labels))/len(labels),size=10000)
    draws=np.vstack((np.ones(len(labels)),draws))
    out=[]
    for top in ('repeat_wrong','repeat_foil'):
        numer=draws@(A.T@np.stack([fx[k+'_'+top]for k in keys],1))
        denom=draws@(A.T@np.stack([fx[k+'_both_wrong']for k in keys],1))
        z=np.divide(numer,denom,out=np.full_like(numer,np.nan),where=denom>0)
        V={k:v for k,v in zip(keys,z.T)}
        V['M-D_split']=z[:,3]-z[:,1];V['M-D_shared']=z[:,2]-z[:,0];V['I']=V['M-D_split']-V['M-D_shared']
        for k,t in V.items():
            low,hi=np.nanquantile(t[1:],[.025,.975])
            out.append(dict(metric=top,scope=k,mean=t[0],low=low,high=hi,defined=int(np.isfinite(t[1:]).sum())))
    return out
def compare(d,doc,idx,X,ext,truth):
    ids=doc['ids']
    op=np.array([truth[u]['op']for u in ids])
    axis=np.array([truth[u]['axis']for u in ids])
    pos=np.array([truth[u]['pos']for u in ids])
    families=sorted(set(truth[u]['family']for u in ids))
    assert len(families)==120 and len(np.unique(op))==30
    mapping={(truth[u]['family'],truth[u]['pos']):j for j,u in enumerate(ids)}
    ix=np.array([[mapping[f,v]for f in families]for v in range(3)])
    assert np.array_equal(pos[ix],np.broadcast_to(np.arange(3)[:,None],ix.shape))
    mask=np.ones(len(ids),bool)
    arms=layout('O','N');S=ext['pass_count']
    frames=[];results={};per=[]
    for w in [1,WORLDS]:
        Y=(S>=w).astype(np.int8)
        fx,seeds=analyze(arms,X,Y,idx)
        # 'any' and 'all' in the common analysis refer to first-world execution throughout.
        for v in 'DM':
            sel=[idx[enumerated(v,k,'OB00')]for k in SEEDS]
            fx[v+'_direct_A']=np.mean(Y[sel],0)
        tag='single'if w==1 else'multi'
        results[tag]=fx
        for k,r in seeds.items():per.append(dict(test=tag,k=k,**{x:np.mean(y)for x,y in r.items()}))
        g=dump(d,tag,op,mask,fx)
        print(tag,{k:round(g[k]['mean']*100,2)for k in ['D_direct_A','M_direct_A','D_shared_A','M_shared_A','D_shared_C','D_split_C','M_shared_C','M_split_C','I_C','I_S','J_C']},flush=True)
    csvfile(d/'seeds.csv',per)
    a=detail(arms,idx,X,(S==WORLDS).astype(np.int8),ext,ix)
    for v in 'DM':
        for k in ('shared','split'):
            block=v+'_'+k+'_'
            assert np.isclose(np.mean(results['multi'][block+'S']),np.mean([a[block+t].mean()for t in ('base','paraphrase','contrast')]))
            assert np.allclose(a[block+'spurious'],results['single'][block+'A']-results['multi'][block+'A'])
    dump(d,'interpretation',op,mask,a)
    csvfile(d/'conditional.csv',ratios(a,op))
    for mode in ('single','multi'):
        for v in 'DM':
            for k in ('shared','split'):
                row=results[mode]
                for name in sorted(set(axis)):
                    p=axis==name
                    frames.append(dict(test=mode,arm=v,group=k,axis=name,n=int(p.sum()),
                       **{z:float(row[v+'_'+k+'_'+z][p].mean())for z in ('A','C','S','L','any','all')}))
    csvfile(d/'by_axis.csv',frames)
    g=dump(d,'strict_change',op,mask,diff(results['multi'],results['single']))
    print('change I_C',g['I_C'],flush=True)
    curves=[]
    for v in 'DM':
        for g in ('OB','ON'):
            k=[j for key,j in idx.items()if key[0]==v and key.split('_')[1].startswith(g)]
            for w in (1,2,4,8,16,32):
                good=S[k]>=w
                curves.append(dict(arm=v,prompt=g,worlds=w,n=good.size,rate=good.mean(),success=int(good.sum()),
                    runs=int((ext['run_count'][k]>=w).sum()),weak=int((S[k]>0).sum()),reversals=int(ext['foil'][k].sum())))
    csvfile(d/'worlds.csv',curves)
    for name in ('repeat_foil','repeat_wrong','both_wrong','all3','pair_ok','contrast_same'):
        print(name,[round(100*a[k+'_'+name].mean(),2)for k in ['D_shared','D_split','M_shared','M_split','M-D_split','I']],flush=True)
def run(m):
    os.umask(0o077)
    lock=verify(m);doc=load();d=path(m).parent;ids=doc['ids']
    assert not (d/'graded.json').exists()
    gen,exe,locks=[read(d/(n+'.json'))for n in ('generated','execution','policies')]
    keys=sorted(gen);idx={k:i for i,k in enumerate(keys)}
    X=unpack(ids,keys,exe,gen)
    assert validate(layout('O','N'),idx,X['fp'],locks)==set(locks)
    truth=read(REF)
    assert truth['files']==sig()and truth['public']==sha(PUB)
    ref=truth['answers']
    assert set(ref)==set(ids)
    ext,spent=assess(doc,gen,exe,keys,ref)
    np.savez_compressed(d/'cases.npz',ids=ids,keys=keys,**X,**ext)
    compare(d,doc,idx,X,ext,ref)
    digests={p.name:sha(p)for p in [*d.glob('*.csv'),d/'cases.npz']}
    print('graded',write(d/'graded.json',dict(inputs=sha(path(m)),files=digests,code=sha(Path(__file__)),reference=sha(REF),spent=spent)))
if __name__=='__main__':run(sys.argv[1])
