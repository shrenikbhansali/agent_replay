"""Check both factors in 76 without substituting additional outcomes."""
from crossover import *
from stability_report import data,differences,TASK_IDS,audit
from migration_schedule import errors,reference
import stability
import stats_io as io
from panel_report import aggregate,verified
import panel_risk as risk


def collect():
    raw,_,prev=data()
    assert prev==load(stability.WORK/'valid.json')['receipts']
    old={'D':'B','E':'A'}
    sig=digest(PROOF);locked=validate(sig)
    receipts={};measures=[]
    for v in VARIANTS:
        for t in TASK_IDS:
            z=raw[v,t]={k:np.zeros_like(x) for k,x in raw['A',t].items()}
            z['err'][:]=-1
    for v,side,part in parts():
        root,=[p.parent for p in io.RUNS.glob(runkey(v,side,part)+'_*/done.json')]
        info=load(root/'done.json')
        assert info['signature']==sig
        check_digest(root,info)
        assert load(root/'args.json')==dict(v=v,side=side,part=part,signature=sig)
        hashes=load(root/'hashes.json')
        assert all(hashes[k]==h for k,h in locked['code'].items())
        assert [z['task'] for z in info['compute']]==TASK_IDS
        op,dev=config(v)
        for z in info['compute']:
            t=z['task']
            x=restore(root/f'out_{t}.npz')
            ix=x['idx']
            assert len(ix)==z['n'] and np.array_equal(ids(v,side,t,part),ix)
            assert np.array_equal(ix,stability.ids(old[v],side,t,part))
            assert z['model']==MODELS[side] and z['backend']==op and dev in z['device'].lower()
            assert np.array_equal([sha(q[:k]) for q,k in zip(x['completion'],x['n_decode'])],x['tok'])
            group=raw[v,t]
            assert np.all(group['err'][side,ix]==-1)
            err=errors(reference(t)[ix],x['pred'])
            group['err'][side,ix]=err
            group['strict'][side,ix]=np.maximum(err,~x['marked'])
            for k in ['tok','pred','marked','limit']:group[k][side,ix]=x[k]
            measures.append(z)
        receipts[root.name]=digest(root/'done.json')
    assert len(receipts)==len(parts())
    assert sum(z['n'] for z in measures)==3*len(VARIANTS)*sum(SIZES[t] for t in TASK_IDS)
    for value in raw.values():assert np.all(value['err']>=0)
    return raw,measures,receipts


def main():
    raw,measures,receipts=collect()
    diffs=[];targets=[];tables=[];risks=[];totals=[]
    _,_,baseline=verified('migration')
    for t in TASK_IDS:
        for u,v in ['AD','BE','AE','BD','AB','DE','OC']:
            r,a=differences(t,raw[u,t],raw[v,t],u+v)
            diffs.extend(r);targets.extend(a)
    for v in VARIANTS:
        rows=baseline[:2].copy()
        for t in TASK_IDS:
            r=audit(t,raw[v,t])
            tables.append(dict(variant=v,**r));rows.append(r)
        local=[]
        for t,record in enumerate(rows):
            for price,strict in [(PRICE,False),(PRICE,True),((1,1,1),False)]:
                results=risk.controls(record,price,strict=strict,migration=True)
                local.extend(dict(panel=t,dataset=TASKS[t],n=SIZES[t],charge=sum(price[1:]),strict=int(strict),
                    **x) for x in results)
        totals.extend(dict(variant=v,**r) for r in aggregate(local,False))
        risks.extend(dict(variant=v,**r) for r in local)
    info=dict(changes=diffs,targets=targets,cases=tables,compute=measures,summary=totals,risk=risks)
    (io.RES/'crossover').mkdir(exist_ok=True)
    files={}
    for name,items in info.items():
        path='crossover/'+name+'.csv'
        io.write(path,items)
        files[path]=digest(io.RES/path)
    for (tag,),rows in io.group(diffs,['compare']).items():
        print(tag,{k:sum(z[k] for z in rows) for k in ['n','tok','pred','err','strict']})
    print(stamp(WORK/'valid.json',dict(receipts=receipts,locked=digest(PROOF),
        parent=digest(stability.WORK/'valid.json'),code=digest(__file__),files=files)))


if __name__=='__main__':main()
