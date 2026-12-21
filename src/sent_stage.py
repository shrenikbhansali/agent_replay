"""One CPU phase of the staged collection in notes 63-64.

Each invocation replays the assignment using earlier outputs only and checks
every hash edge before writing an immutable request for the next workers.
"""
from sent import *
import sent,sys
import stats_io as io

N=sum(SPLITS.values())
ALL=[v for pair in FAMILIES.values() for v in pair]


def context():
    for row in PLAN.read_text().splitlines():
        f=row.split()
        if len(f)==2 and len(f[0])==64:assert digest(ROOT/f[1])==f[0],row
    info=load(DEST/'input.json')
    assert info['plan']==digest(PLAN)
    for k,v in info['sources'].items():assert digest(ROOT/'env'/f'qa_{k}.json')==v
    keys=restore(DEST/'keys.npz',info['keys'])
    y=keys['y']
    assert len(y)==N and np.isin(y,[0,1]).all()
    tokens={}
    for k in sorted(set(TOKENS.values())):
        p=DEST/(k+'.json')
        meta=load(p)
        assert digest(DEST/'input.json')==meta['input']
        with np.load(DEST/(k+'.npz')) as z:assert np.array_equal(keys['uid'],z['uid'])
        tokens[k]=digest(p)
    return y,tokens


def request(stage,bits):
    """Generate requests in a fixed random order. 1 means incorrect, -1 missing."""
    req={k:[] for k in ALL}
    records=[]
    for fam,(old,new) in FAMILIES.items():
        for i,(task,n) in enumerate(SPLITS.items()):
            order,rng=indices(fam,i)
            assert len(order)==n
            n0=n//4
            a=bits[old][order];b=bits[new][order]
            expected=np.zeros(n,bool)
            record=dict(family=fam,dataset=task,n=n,stage=stage,n0=n0)
            if stage=='pilot':
                req[new].append(order[:n0])
                assert (a==-1).all() and (b==-1).all()
            else:
                assert (b[:n0]>=0).all()
                c0=int(b[:n0].sum())
                L=int(decision1(n,c0));p=n-L
                assert n0<=p<n
                record.update(c0=c0,L=L,prefix=p)
                if stage=='extend':
                    assert (b[n0:]==-1).all()
                    req[new].append(order[n0:p])
                else:
                    assert (b[:p]>=0).all()
                    c=int(b[:p].sum())
                    h=int(decision2(n,L,c))
                    assert 0<h<L
                    record.update(c=c,h=h)
                    if stage=='suffix':
                        assert (b[p:]==-1).all()
                        req[new].append(order[p:n-h])
                    else:
                        assert (b[:n-h]>=0).all() and (b[n-h:]==-1).all()
                        candidates=np.flatnonzero(b==1)
                        m=len(candidates)
                        d=min(m,h)
                        query=rng.choice(candidates,size=d,replace=False)
                        expected[query]=True
                        record.update(observed=m,requested=d,total=n-h+d,overflow=m>d,
                                      from_suffix=int(sum(query>=p)))
                        if stage=='check':
                            req[old].append(order[query])
                        elif stage=='verify':
                            assert np.array_equal(a>=0,expected)
                            record['estimate']=estimate(n,L,h,m,a[query],query>=p)
                            req[old].append(order[~expected])
                            req[new].append(order[n-h:])
                        else:raise ValueError
            if stage!='verify':assert (a==-1).all()
            records.append(record)
    return {k:np.sort(np.concatenate(v)) if v else np.empty(0,dtype=int) for k,v in req.items()},records


def save(stage,req,records,tokens,prior):
    folder=io.RES/'sentiment'
    folder.mkdir(exist_ok=True)
    f=DEST/(stage+'.npz')
    z=DEST/(stage+'.json')
    assert not z.exists() and not f.exists()
    csv=f'sentiment/{stage}.csv'
    io.write(csv,records)
    with f.open('xb') as fp:np.savez(fp,**req)
    meta=dict(stage=stage,plan=digest(PLAN),policy=digest(sent.__file__),tokens=tokens,prior=prior,
              cpu=digest(__file__),file=digest(f),summary=digest(io.RES/csv),
              count={k:len(v) for k,v in req.items()})
    if stage=='verify':
        assert len(records)==9 and all(q['total']<=q['n'] for q in records)
        meta['commit']=stamp(DEST/'commit.json',dict(estimates=records,summary=meta['summary'],
                                cpu=meta['cpu'],prior=prior,validation_request=digest(f)))
        print('committed',meta['commit'])
    print(stage,meta['count'],stamp(z,meta))


def result(stage,name,ids,signature):
    run,=[p.parent for p in io.RUNS.glob('sent_'+stage+'_'+name+'_*/done.json')]
    r=load(run/'done.json')
    assert load(run/'args.json')==dict(stage=stage,model=name,signature=signature)
    assert (r['model'],r['stage'],r['signature'])==(name,stage,signature)
    assert digest(run/'code/sent.py')==digest(sent.__file__)
    assert digest(run/'code/sent_eval.py')==digest(ROOT/'src/sent_eval.py')
    a=restore(run/'pred.npz',r['file'])
    assert np.array_equal(a['idx'],ids)
    assert np.array_equal(a['pred'],a['logits'].argmax(1))
    assert r['flips']==0 and r['max_error']==0 and len(ids)==r['n']
    return a,dict(**r,run=run.name,receipt=digest(run/'done.json'))


def previous(stage,req,records,tokens,prior,bits,y):
    z=DEST/(stage+'.json')
    signature=digest(z)
    link=load(z)
    assert link['tokens']==tokens and link['stage']==stage
    assert link['plan']==digest(PLAN) and link['policy']==digest(sent.__file__)
    assert link['cpu']==digest(__file__) and link['prior']==prior
    assert link['summary']==digest(io.RES/'sentiment'/(stage+'.csv'))
    if stage=='verify':
        assert digest(DEST/'commit.json')==link['commit']
        assert load(DEST/'commit.json')['estimates']==records
    ids=restore(DEST/(stage+'.npz'),link['file'])
    out=[]
    for name in ALL:
        ix=req[name]
        assert np.array_equal(ix,ids[name])
        assert len(ix)==link['count'][name]
        if not len(ix):continue
        assert np.array_equal(ix,np.unique(ix)) and (bits[name][ix]<0).all()
        a,r=result(stage,name,ix,signature)
        bits[name][ix]=(a['pred']!=y[ix]).astype(np.int8)
        out.append(r)
    prior.append(dict(stage=stage,request=signature,runs={r['run']:r['receipt'] for r in out}))
    return out


def run(target):
    y,tokens=context()
    prior=[];compute=[]
    bits={k:np.full(N,-1,dtype=np.int8) for k in ALL}
    for stage in STAGES:
        req,records=request(stage,bits)
        if stage==target:
            save(stage,req,records,tokens,prior)
            return
        compute+=previous(stage,req,records,tokens,prior,bits,y)
    assert target=='report'
    rows=[]
    for r in records:
        fam,task=r['family'],r['dataset']
        i=list(SPLITS).index(task)
        old,new=FAMILIES[fam]
        a=bits[old][section(i)];b=bits[new][section(i)]
        assert min(a.min(),b.min())>=0
        count=np.bincount(2*a+b,minlength=4).tolist()
        n=sum(count);assert n==r['n']
        truth=count[1]/n
        rows.append(dict(**r,n00=count[0],n01=count[1],n10=count[2],n11=count[3],X=float(a.mean()),Y=float(b.mean()),
                         truth=truth,error=r['estimate']-truth))
        print(fam,task,'T',count[1],'error %',round(100*(r['estimate']-truth),5),'observed',r['total'])
    assert sum(v['n'] for v in compute)==2*N*len(FAMILIES)
    assert sum(v['n'] for v in compute if v['stage']!='verify')==sum(r['total'] for r in rows)
    path=DEST/'paired.npz'
    with path.open('xb') as f:np.savez(f,**bits)
    io.write('sentiment/cases.csv',rows)
    io.write('sentiment/compute.csv',compute)
    print(stamp(DEST/'valid.json',dict(prior=prior,file=digest(path),cpu=digest(__file__),
                     cases=digest(io.RES/'sentiment/cases.csv'),compute=digest(io.RES/'sentiment/compute.csv'))))


if __name__=='__main__':run(sys.argv[1])
