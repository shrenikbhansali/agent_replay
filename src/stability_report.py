"""Study 76. Score all retained task repetitions, including every discrepancy."""
from stability import *
from migration_schedule import errors,reference,stream
from migration_stage_observed import summarize
import stats_io as io
from panel_report import aggregate,verified
import panel_risk as risk
import reserve

TASK_IDS=[2,3]
VISITS=['O',*VARIANTS]


def data():
    records=load(BASE/'valid.json')
    out={}
    compute=[];receipts={}
    for visit in VISITS:
        for t in TASK_IDS:
            size=(3,SIZES[t])
            out[visit,t]=dict(err=np.full(size,-1,np.int8),strict=np.full(size,-1,np.int8),
                tok=np.full(size,'',dtype='<U64'),pred=np.full(size,'',dtype=object),
                marked=np.zeros(size,bool),limit=np.zeros(size,bool))
    def add(v,t,side,root):
        x=restore(root/f'out_{t}.npz')
        frame=out[v,t]
        ix=x['idx']
        assert len(ix)==len(np.unique(ix)) and ix.min()>=0 and ix.max()<SIZES[t]
        assert np.all(frame['err'][side,ix]==-1)
        assert np.array_equal([sha(q[:k]) for q,k in zip(x['completion'],x['n_decode'])],x['tok'])
        e=errors(reference(t)[ix],x['pred'])
        frame['err'][side,ix]=e
        frame['strict'][side,ix]=np.maximum(e,~x['marked'])
        for k in ['tok','pred','marked','limit']:frame[k][side,ix]=x[k]
        return ix
    for name,h in records['receipts'].items():
        root=io.RUNS/name
        assert digest(root/'done.json')==h
        info=load(root/'done.json')
        check_digest(root,info)
        for job in info['compute']:
            if job['task'] in TASK_IDS:add('O',job['task'],job['side'],root)
    for t in TASK_IDS:
        z=restore(folder(t)/'full.npz',records['files'][str(t)])
        for k in ['err','strict','pred','tok']:
            assert np.array_equal(z['token' if k=='tok' else k],out['O',t][k])
    sig=digest(PROOF);locked=validate(sig)
    for v,side,part in parts():
        root,=[p.parent for p in io.RUNS.glob(runkey(v,side,part)+'_*/done.json')]
        info=load(root/'done.json')
        assert info['signature']==sig
        check_digest(root,info)
        assert load(root/'args.json')==dict(v=v,side=side,part=part,signature=sig)
        hashes=load(root/'hashes.json')
        assert all(hashes[k]==h for k,h in locked['code'].items())
        assert set(z['task'] for z in info['compute'])==set(TASK_IDS)
        op,dev=config(v)
        for z in info['compute']:
            t=z['task']
            ix=add(v,t,side,root)
            assert len(ix)==z['n'] and np.array_equal(ids(v,side,t,part),ix)
            assert z['model']==MODELS[side] and z['backend']==op and dev in z['device'].lower()
            compute.append(z)
        receipts[root.name]=digest(root/'done.json')
    assert len(receipts)==len(parts())
    assert sum(z['n'] for z in compute)==3*len(VARIANTS)*sum(SIZES[t] for t in TASK_IDS)
    for value in out.values():assert np.all(value['err']>=0)
    return out,compute,receipts


def audit(t,z):
    seq=order(t)
    y=z['err'][0]
    physical=stream(t,lambda wave,ix,s,c:z['pred'][0,ix].tolist())
    s=physical['K'];c=physical['C'];j=physical['J']
    assert physical['spent']<=SIZES[t]
    assert j==reserve.reviews(SIZES[t],WEIGHT,c)
    q=review(t,seq[:s][y[seq[:s]]==1],j)
    for side in [1,2]:
        f=int(np.count_nonzero(z['err'][side,q]==0))
        physical['f'+str(side)]=f
        physical['t'+str(side)]=(c/s)*f/max(j,1)
    physical['dataset']=TASKS[t]
    return summarize(t,{t:physical},z)


def differences(t,f,g,tag):
    rows=[];targets=[]
    for side,model in enumerate(MODELS):
        th=dict(dataset=TASKS[t],side=side,model=model,compare=tag,n=SIZES[t])
        diff={k:int(np.sum(f[k][side]!=g[k][side])) for k in f}
        changed=f['pred'][side]!=g['pred'][side]
        val=sum(1 for p,q in zip(f['pred'][side,changed],g['pred'][side,changed]) if not good(p,q))
        assert diff['err']<=diff['pred']<=diff['tok']
        rows.append(dict(**th,**diff,numeric_change=val,err_a=int(f['err'][side].sum()),
            err_b=int(g['err'][side].sum()),bad_to_good=int((f['err'][side]>g['err'][side]).sum())))
        if not side:continue
        for field in ['err','strict']:
            a=f[field][0]*(1-f[field][side])
            b=g[field][0]*(1-g[field][side])
            targets.append(dict(**th,score=field,total_a=a.sum(),total_b=b.sum(),both=int(a@b.astype(int)),
                 changed=int(np.count_nonzero(a!=b)),delta_pp=100*(b.mean()-a.mean())))
    return rows,targets


def controls75():
    records=[]
    for option in ['eager','sdpa','math']:
        root,=[p.parent for p in io.RUNS.glob('compare_mig_'+option+'_*/done.json')]
        assert load(root/'done.json')['evidence']==digest(root/'evidence.json')
        for t in TASK_IDS:
            ref=reference(t)
            a=restore(root/f'normal_{t}.npz')
            for setting in ['same','same_batches','new_batches','subset']:
                b=restore(root/f'{setting}_{t}.npz')
                ix=b['idx'];ref_sub=ref[ix]
                q=np.array([np.where(a['idx']==i)[0].item() for i in ix])
                y=errors(ref_sub,a['pred'][q]);x=errors(ref_sub,b['pred'])
                diff=a['pred'][q]!=b['pred']
                vals=sum(1 for p,u in zip(a['pred'][q][diff],b['pred'][diff]) if not good(p,u))
                records.append(dict(backend=option,setting=setting,task=TASKS[t],n=len(ix),
                    tokens=int(sum(a['tok'][q]!=b['tok'])),string=int(diff.sum()),
                    values=vals,grades=int(sum(y!=x)),errors_before=int(y.sum()),errors_after=int(x.sum())))
    return records


def main():
    _,_,original=verified('migration')
    raw,compute,receipts=data()
    summary=[];targets=[];cases=[];risk_rows=[];pooled=[];cross=[]
    for t in TASK_IDS:
        for u,v in [('O','C'),('A','B'),('A','C'),('O','A')]:
            r,a=differences(t,raw[u,t],raw[v,t],u+v)
            summary.extend(r);targets.extend(a)
    for v in VISITS:
        block=original[:2].copy()
        for t in TASK_IDS:
            r=audit(t,raw[v,t]);cases.append(dict(variant=v,**r));block.append(r)
            for i in (1,2):
                h=float(original[t]['t'+str(i)])
                if v=='O':
                    assert h==r['t'+str(i)]
                    assert int(original[t]['T'+str(i)])==r['T'+str(i)]
                truth=r['T'+str(i)]/r['n']
                q=r['t'+str(i)]
                cross.append(dict(variant=v,dataset=TASKS[t],side=i,n=r['n'],original_paid=h,
                    replay=q,truth=truth,paid_error_pp=100*(h-truth),replay_error_pp=100*(q-truth)))
        local=[]
        for t,record in enumerate(block):
            for price,strict in [(PRICE,False),(PRICE,True),((1,1,1),False)]:
                results=risk.controls(record,price,strict=strict,migration=True)
                local.extend(dict(panel=t,dataset=TASKS[t],n=SIZES[t],charge=sum(price[1:]),strict=int(strict),
                     **r) for r in results)
        pooled.extend(dict(variant=v,**r) for r in aggregate(local,False))
        risk_rows.extend(dict(variant=v,**r) for r in local)
    info={'changes':summary,'targets':targets,'controls75':controls75(),'compute':compute,
          'cases':cases,'cross':cross,'risk':risk_rows,'summary':pooled}
    (io.RES/'stability').mkdir(exist_ok=True)
    files={}
    for name,items in info.items():
        path='stability/'+name+'.csv'
        io.write(path,items)
        files[path]=digest(io.RES/path)
    for tag in ['OC','AB','AC','OA']:
        print(tag,{k:sum(z[k] for z in summary if z['compare']==tag) for k in ['n','tok','pred','err','strict']})
    print(stamp(WORK/'valid.json',dict(receipts=receipts,locked=digest(PROOF),original=digest(BASE/'valid.json'),
          code={name:digest(ROOT/'src'/name) for name in ['stability_report.py','panel_risk.py','dense.py']},files=files)))


if __name__=='__main__':main()
