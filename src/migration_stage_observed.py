"""Study 75 sensitivity. Preserve the original 74 observations.

Run only after recording the failed consistency check. The numeric
generation rows are descriptive, with no fixed-response interpretation.
Do not edit the signed original verifier or any worker output.
"""
from migration import *
from migration_schedule import reference,errors
import stats_io as io
import reserve
import csv

# Partition only the withheld verification. Deployment never sees other grades.
def parts(t,side):
    return 2 if t==2 and side in (1,2) else 1


def seal():
    protocol()
    inp=load(BASE/'input.json')
    assert inp['plan']==digest(PLAN)
    hashes=[];ordhash=[]
    for t,n in enumerate(SIZES):
        z,meta=get_tokens(t)
        assert len(z['lens'])==n and meta['code']==digest(ROOT/'src/migration_tokens.py')
        assert meta['letters']==z['letters'].tolist()
        assert inp['tasks'][t]['n']==n and inp['tasks'][t]['name']==TASKS[t]
        sched=schedule(t)
        assert np.array_equal(sched['order'],order(t))
        assert np.array_equal(sched['counts'],reserve.table(n,WEIGHT))
        for m in MODELS:
            man=load(ROOT/'env'/(m+'.json'))
            assert man['model_type']=='olmo2'
            for k,v in meta['files'].items():assert v==man['files'][k]['sha256']
        hashes.append(digest(folder(t)/'tokens.json'));ordhash.append(sha(sched['order']))
    info=dict(plan=digest(PLAN),input=digest(BASE/'input.json'),tokens=hashes,orders=ordhash,
              models={m:digest(ROOT/'env'/(m+'.json')) for m in MODELS},
              cpu={f:digest(ROOT/'src'/f) for f in CPU},code={f:digest(ROOT/'src'/f) for f in CODE},
              prices=PRICE,seed=SEED)
    print(stamp(plan('screen'),info))


def replay(task,root,z,err):
    n=SIZES[task]
    indices=order(task)
    lines=(root/'waves.jsonl').read_text().splitlines()
    assert len(lines)%2==0
    s=c=0;prev='';waves=len(lines)//2
    idx=z['idx']
    assert np.array_equal(idx,indices[:len(idx)])
    for wave in range(waves):
        size=reserve.batch(n,WEIGHT,s,c)
        assert size>0
        q,r=lines[2*wave:2*wave+2]
        req=dict(mode='ask',wave=wave,task=task,K=s,C=c,size=size,ids=sha(indices[s:s+size]),prior=prev)
        assert json.loads(q)==req
        val=hpred(z['pred'][s:s+size].tolist())
        prev=hashlib.sha256((q+val).encode()).hexdigest()
        assert json.loads(r)==dict(wave=wave,chain=prev,answer=val)
        stop=s+size
        count=c+int(err[s:stop].sum())
        assert stop<=len(idx)
        if stop+WEIGHT*reserve.reviews(n,WEIGHT,count)>n:
            assert size==1 and wave==waves-1 and count==c+1
        else:s,c=stop,count
    assert stop==len(idx)
    cumulative=np.arange(1,stop+1)+WEIGHT*reserve.table(n,WEIGHT)[np.cumsum(err)]
    assert s==np.searchsorted(cumulative,n,side='right')
    j=reserve.reviews(n,WEIGHT,c);spent=stop+WEIGHT*j
    assert 0<=n-spent and (spent==n or s<stop)
    assert s>=n//(WEIGHT+1) and s>0
    record=dict(task=task,n=n,K=s,C=c,J=j,Y=stop,reject=stop-s,spent=spent,left=n-spent,waves=waves)
    ix=idx[:s][err[:s]==1]
    assert len(ix)==c
    return record,review(task,ix,j)


def check_run(stage,task,side,part,receipts,compute,frames):
    base=runfile(stage,task,side,part)
    root,=[f.parent for f in io.RUNS.glob(base+'_*/done.json')]
    info=load(root/'done.json')
    check_digest(root,info)
    assert load(root/'args.json')==dict(stage=stage,task=task,side=side,part=part,signature=digest(plan(stage)))
    assert info['request']==digest(plan(stage)) and info['model']==MODELS[side]
    actual=load(root/'hashes.json')
    for file,h in load(plan('screen'))['code'].items():assert actual[file]==h
    jobs=info['compute']
    assert len(jobs)==len({j['task'] for j in jobs})
    for j in jobs:
        t=j['task']
        assert j['stage']==stage and j['side']==side and (t==task or task==-1)
        out=restore(root/f'out_{t}.npz')
        ix=out['idx']
        assert len(ix)==len(np.unique(ix))==j['n']
        assert len(ix)>0 and ix.min()>=0 and ix.max()<SIZES[t]
        if t<2:
            v=out['logits']
            num=get_tokens(t)[0]['choices'][ix]
            fit=np.where(np.arange(len(LETTERS))[None,:]<num[:,None],v,-np.inf)
            assert np.array_equal(np.argmax(fit,axis=1).astype(str),out['pred'])
        else:
            assert np.array_equal([sha(row[:stop]) for row,stop in zip(out['completion'],out['n_decode'])],out['tok'])
        err=errors(reference(t)[ix],out['pred'])
        group=frames[t]
        assert (group['err'][side,ix]==-1).all()
        group['err'][side,ix]=err
        group['strict'][side,ix]=np.maximum(err,~out['marked']) if t>=2 else err
        group['pred'][side,ix]=out['pred']
        group['tok'][side,ix]=out['tok']
        if t<2:group['logits'][side,ix]=v
        # A cross-device disagreement must be logged and resolved explicitly.
        if j['ctrl_grade_diff'] or j['ctrl_token_diff'] or j['ctrl_logit_diff']>=1e-4:
            print('warning',root,j,flush=True)
        assert j['ctrl_logit_diff']<1e-4
        if t<2:assert j['ctrl_grade_diff']==j['ctrl_token_diff']==0
        else:assert 0<=j['ctrl_grade_diff']<=j['ctrl_token_diff']<=j['control_n']
        compute.append(dict(**j,worker=root.name,price=PRICE[side]))
    receipts[root.name]=digest(root/'done.json')
    if stage=='screen':
        r,q=replay(task,root,out,err)
        assert r==info['decision']
        return r,q
    return {j['task']:restore(root/('out_'+str(j['task'])+'.npz'))['idx'] for j in jobs}


def save(stage,items,usage,records,**kwargs):
    dest=BASE/({'review':'request.npz','verify':'verify.npz'}[stage])
    assert not plan(stage).exists()
    with dest.open('xb') as f:np.savez(f,**items)
    meta=dict(launch=digest(plan('screen')),file=digest(dest),receipts=usage,plans=records,
              count={k:len(v) for k,v in items.items() if k.count('_')==2},**kwargs)
    print('committed',stage,meta['count'],stamp(plan(stage),meta))


def check(stage,items,usage,records):
    meta=load(plan(stage))
    assert meta['launch']==digest(plan('screen')) and meta['receipts']==usage and meta['plans']==records
    dest=BASE/({'review':'request.npz','verify':'verify.npz'}[stage])
    sealed=restore(dest,meta['file'])
    assert set(items)==set(sealed)
    for k,v in sealed.items():assert np.array_equal(v,items[k]),k
    return meta


def summarize(t,records,z):
    assert (z['err']>=0).all()
    y,x1,x2=z['err']
    r=records[t];n=SIZES[t]
    counts=np.bincount(4*x1+2*x2+y,minlength=8)
    result=dict(**r,**{f'n{i:03b}':int(v) for i,v in enumerate(counts)},
                m=int(y.sum()),m1=int(x1.sum()),m2=int(x2.sum()))
    for i,x in enumerate((x1,x2),1):
        G=((x==0)&(y==1));rev=((x==1)&(y==0))
        T=int(G.sum());U=int(rev.sum())
        assert T-U==int(y.sum()-x.sum())
        result['T'+str(i)]=T;result['U'+str(i)]=U
        result['error'+str(i)]=r['t'+str(i)]-T/n
    seq=order(t)
    cost=np.arange(1,n+1)+WEIGHT*reserve.table(n,WEIGHT)[np.cumsum(y[seq])]
    assert r['K']==int((cost<=n).sum())
    assert r['C']==int(y[seq[:r['K']]].sum())
    sy,sx1,sx2=z['strict']
    strict=np.bincount(4*sx1+2*sx2+sy,minlength=8)
    result.update({f'strict{i:03b}':int(v) for i,v in enumerate(strict)})
    return result


def run(target):
    protocol()
    launch=load(plan('screen'))
    for f,h in launch['cpu'].items():assert digest(ROOT/'src'/f)==h,f
    assert launch['input']==digest(BASE/'input.json')
    frames=[]
    for t,n in enumerate(SIZES):
        frames.append(dict(err=np.full((3,n),-1,np.int8),strict=np.full((3,n),-1,np.int8),
                           pred=np.full((3,n),'',dtype=object),tok=np.full((3,n),'',dtype='<U64'),
                           logits=np.zeros((3,n,len(LETTERS)),np.float32)))
    receipts={};compute=[];screens=[];items={}
    for t in range(len(TASKS)):
        r,q=check_run('screen',t,0,0,receipts,compute,frames)
        screens.append(r)
        for i in (1,2):items[f's{i}_t{t}_p0']=q
    if target=='request':
        io.write('migration/screen.csv',screens)
        return save('review',items,receipts,screens)
    check('review',items,receipts,screens)
    for i in (1,2):
        out=check_run('review',-1,i,0,receipts,compute,frames)
        for t in range(len(TASKS)):
            assert np.array_equal(items[f's{i}_t{t}_p0'],out.get(t,[]))
    physical=[];requests={}
    for t,r in enumerate(screens):
        q=items[f's1_t{t}_p0'];z=frames[t]
        d=dict(**r,dataset=TASKS[t])
        for i in (1,2):
            f=int(np.count_nonzero(z['err'][i,q]==0))
            d['f'+str(i)]=f
            d['t'+str(i)]=(r['C']/r['K'])*f/max(1,r['J'])
        physical.append(d)
        for i in range(3):
            ctrl=np.flatnonzero(z['err'][i]>=0)[:(16 if t<2 else 8)]
            assert len(ctrl)>0
            for j,a in enumerate(np.array_split(np.flatnonzero(z['err'][i]<0),parts(t,i))):
                tag=f's{i}_t{t}_p{j}'
                requests[tag]=a
                requests[tag+'_idx']=ctrl
                requests[tag+'_pred']=z['pred'][i,ctrl].astype(str)
                requests[tag+'_tok']=z['tok'][i,ctrl]
                if t<2:requests[tag+'_logits']=z['logits'][i,ctrl]
    assert sum(x['spent'] for x in physical)==sum(v['n']*v['price'] for v in compute)
    p=BASE/'estimates.csv'
    if target=='commit':
        with p.open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(physical[0]));w.writeheader();w.writerows(physical)
        changed=[r for r in compute if r['ctrl_grade_diff']>0]
        assert changed and all(r['task']>=2 for r in changed)
        io.write('migration/pre_validation_checks.csv',compute)
        return save('verify',requests,receipts,physical,estimates=digest(p),request=digest(plan('review')),
                verifier=digest(__file__),addendum=digest(ROOT/'notes/75_ordercheck.md'),generation_discrepancies=changed,
                interpretation='fixed observations for MC only, descriptive generated responses',
                controls=digest(io.RES/'migration/pre_validation_checks.csv'))
    assert target=='validation'
    verified=check('verify',requests,receipts,physical)
    assert verified['estimates']==digest(p) and verified['request']==digest(plan('review'))
    assert verified['controls']==digest(io.RES/'migration/pre_validation_checks.csv')
    assert verified['verifier']==digest(__file__) and verified['addendum']==digest(ROOT/'notes/75_ordercheck.md')
    assert verified['generation_discrepancies']==[r for r in compute if r['ctrl_grade_diff']>0]
    for t in range(len(TASKS)):
        for side in range(3):
            for part in range(parts(t,side)):
                want=requests[f's{side}_t{t}_p{part}']
                if not len(want):continue
                got=check_run('verify',t,side,part,receipts,compute,frames)
                assert np.array_equal(want,got[t])
    assert sum(r['n'] for r in compute)==3*sum(SIZES)
    summary=[summarize(t,physical,z) for t,z in enumerate(frames)]
    files={}
    for t,z in enumerate(frames):
        p=folder(t)/'full.npz'
        with p.open('xb') as f:np.savez(f,err=z['err'],strict=z['strict'],pred=z['pred'].astype(str),token=z['tok'])
        files[str(t)]=digest(p)
    io.write('migration/cases.csv',summary)
    io.write('migration/compute.csv',compute)
    print(stamp(BASE/'valid.json',dict(commit=digest(plan('verify')),files=files,receipts=receipts,
           cases=digest(io.RES/'migration/cases.csv'),compute=digest(io.RES/'migration/compute.csv'))))


if __name__=='__main__':
    if sys.argv[1]=='launch':seal()
    else:run(sys.argv[1])
