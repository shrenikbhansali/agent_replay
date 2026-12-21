"""Plan, commit and validate with separate signed GPU job inputs for each phase."""
from inc import *
import rare
import square as sq
import datetime


def find(sid,stage):
    row=CASES[sid]
    entry=[p.parent for p in RUNS.glob(f'inc2_{stage}_{name(*row)}_*/complete.json')]
    assert len(entry)==1,(row,stage,entry)
    d=entry[0]
    meta=load(d/'complete.json')
    assert meta['signature']==digest(link(sid,stage))
    assert meta['sid']==sid and meta['stage']==stage
    z=arrays(d/'data.npz',meta['output'])
    for k,r in meta['infer'].items():
        assert z[k].shape==(r['n'],18) and z[k+'_rows'].shape==(r['n'],)
    return d,z,meta


def identity(sid):
    task,model,seed=CASES[sid]
    return dict(sid=sid,old=SETS[task],new=SETS[1-task],model=model,seed=seed)


def truth(j):
    y=arrays(DEST/'test_keys.npz',load(DEST/'extraction.json')['test_keys.npz'])['grades']
    return y[sum(TEST[:j]):sum(TEST[:j+1])]


def stamp(**kw):
    return dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),worker=digest(Path(__file__)),
                estimator=digest(ROOT/'src/rare.py'),score=digest(ROOT/'src/square.py'),**kw)


def assignment(sid):
    work=directory(sid)
    info=load(link(sid,'first'))
    z=arrays(work/'assignment.npz',info['file'])
    return z['side'],list(np.array_split(z['fold'],2)),info['budget']


def first_grades(sid,data):
    task=CASES[sid][0]
    side,_,_=assignment(sid)
    y=truth(task)
    first={}
    for k in BRANCHES:
        x=np.full(len(y),-1,dtype=np.int8)
        for j,m in enumerate(('old',k)):
            idx=data[m+'_rows']
            assert np.array_equal(idx,np.flatnonzero(side==j))
            x[idx]=2*j+(data[m].argmax(1)!=y[idx])
        assert (x>=0).all()
        first[k]=x
    return first


def schedule(sid,bits):
    # Only bits, assignments and random numbers enter this step.
    side,folds,budget=assignment(sid)
    rng=np.random.default_rng(planseed(sid,'audit'))
    requests={};orders={k:[] for k in SNAPS}
    summary=[]
    for branch in BRANCHES:
        in_log=bits[branch]
        assert np.array_equal(in_log//2,side)
        q=rare.plan(in_log,budget,rng,folds=folds)
        requests[branch]=q
        for i,r in enumerate(q):
            sel=r.selected
            n=len(sel)
            assert set(sel)<=set(folds[i])
            j=r.orient
            if not r.use_srs:assert (in_log[sel]==j).all()
            orders['old'].extend(sel[side[sel]==1])
            orders[branch].extend(sel[side[sel]==0])
            summary.append(dict(**identity(sid),branch=branch,fold=i,n=len(folds[i]),eligible_physical=int(np.isin(in_log[sel],[0,3]).sum()),
               budget=(budget+1-i)//2,selected=n,orient=j,fallback=r.use_srs,
               **{f'log{h}':int(np.sum(r.log==h)) for h in range(4)}))
        assert sum(len(r.selected) for r in q)<=budget
    return requests,{k:np.unique(v).astype(int) for k,v in orders.items()},summary


def prepare(sid):
    folder=directory(sid)
    d,first,a=find(sid,'first')
    bits=first_grades(sid,first)
    orders,idx,rows=schedule(sid,bits)
    out=folder/'request.npz'
    assert not out.exists() and not link(sid,'review').exists()
    np.savez(folder/'first_bits.npz',**bits)
    np.savez(out,**idx,**{f'{name}_{fold}':r.selected for name,q in orders.items() for fold,r in enumerate(q)})
    write(folder/'plan.csv',rows)
    verify=stamp(**identity(sid),file=digest(out),first=digest(d/'complete.json'),trained=d.name,
                 bits=digest(folder/'first_bits.npz'),plan=digest(folder/'plan.csv'),unique={k:len(v) for k,v in idx.items()})
    sig=freeze(link(sid,'review'),verify)
    print('request',sid,sig,verify['unique'],[(r['orient'],r['selected']) for r in rows])


def score(sid):
    task=CASES[sid][0]
    folder=directory(sid)
    req=load(link(sid,'review'))
    bits=arrays(folder/'first_bits.npz',req['bits'])
    idx=arrays(folder/'request.npz',req['file'])
    plans,ids,rows=schedule(sid,bits)
    d,review,a=find(sid,'review')
    y=truth(task)
    result=[]
    assert digest(folder/'plan.csv')==req['plan']
    values={}
    for k in SNAPS:
        q=review[k+'_rows']
        assert np.array_equal(q,idx[k]) and np.array_equal(ids[k],q)
        values[k]=dict(zip(q,(review[k].argmax(1)!=y[q]).astype(int)))
    for k in BRANCHES:
        plan=plans[k]
        for fold,r in enumerate(plan):assert np.array_equal(r.selected,idx[f'{k}_{fold}'])
        answers={int(i):int(values[k if bits[k][i]<2 else 'old'][i]) for r in plan for i in r.selected}
        impossible=sum(bits[k][i] in (1,2) for i in answers)
        estimate=rare.estimate(plan,answers,sq.SCORE)
        assert abs(estimate[2]-estimate[0]-estimate[1])<1e-10
        assert abs(estimate[3]-estimate[0]+estimate[1])<1e-10
        for j,name in enumerate(sq.OBJ):
            result.append(dict(**identity(sid),branch=k,task=name,n=len(y),B=len(y)//500,spent=len(answers),
                impossible=impossible,estimate=float(estimate[j])))
    assert not (folder/'estimates.csv').exists()
    write(folder/'estimates.csv',result)
    sig=freeze(link(sid,'validation'),stamp(**identity(sid),request=digest(link(sid,'review')),estimates=digest(folder/'estimates.csv'),
                    review=digest(d/'complete.json'),completed=d.name))
    print('committed',sid,sig,[(r['branch'],r['estimate']) for r in result if r['task']=='regression'])


def validate(sid):
    task=CASES[sid][0];n=TEST[task]
    folder=directory(sid)
    est=csv_rows(folder/'estimates.csv')
    info=load(link(sid,'validation'))
    assert info['estimates']==digest(folder/'estimates.csv') and info['request']==digest(link(sid,'review'))
    grades=truth(task)
    later=truth(1-task)
    full={k:np.full((n,18),np.nan,dtype='f') for k in SNAPS}
    data={};compute=[];chain=[]
    for stage in PHASES:
        d,worker,a=find(sid,stage)
        chain.append(dict(stage=stage,worker=d.name,out=digest(d/'complete.json')))
        if stage=='first':base=a['adapter']
        assert a['adapter']==base
        for k,r in a['infer'].items():
            compute.append(dict(**identity(sid),stage=stage,snap=k,run=d.name,GPU=a['device'],total=a['total_s'],load=a['setup_s'],
                  train_examples=a['train'].get(k,{}).get('examples',0),train_s=a['train'].get(k,{}).get('seconds',0),
                  train_tokens=a['train'].get(k,{}).get('train',0),train_padded=a['train'].get(k,{}).get('train_padded',0),**r))
            rows=worker[k+'_rows']
            if k.startswith('new_'):
                assert stage=='validation' and np.array_equal(rows,np.arange(len(later)))
                data[k]=worker[k]
            else:
                assert np.isnan(full[k][rows]).all()
                full[k][rows]=worker[k]
    assert all(np.isfinite(z).all() for z in full.values())
    cases=[];real=[];cache={};byclass=[]
    for i,k in enumerate(BRANCHES):
        new=data['new_'+k]
        out=full[k]
        for tag in ('all','known'):
            def choices(z,t):
                if tag=='all':return z.argmax(1)
                return z[:,START[t]:STOP[t]].argmax(1)+START[t]
            old=choices(full['old'],task)
            after=choices(out,task)
            next_=choices(new,1-task)
            pair=np.stack([old!=grades,after!=grades],axis=-1).astype(np.int8)
            p=np.bincount(2*pair[:,0]+pair[:,1],minlength=4)
            cache[k+'_'+tag]=pair
            tab=dict(zip(('n00','n01','n10','n11'),p))
            md=dict(**identity(sid),branch=k,mode=tag,n=n,**tab,
                    x_acc=np.mean(old==grades),y_acc=np.mean(after==grades),new_acc=np.mean(next_==later),
                    pred_new=np.mean((after<START[task])|(after>=STOP[task])),old_new=np.mean((old<START[task])|(old>=STOP[task])),
                    y_old=np.mean((next_<START[1-task])|(next_>=STOP[1-task])),seed_mc=planseed(sid,'replay')+i*11+3*(tag=='known'))
            cases.append(md)
            for g in np.unique(grades):
                pcls=np.bincount(2*pair[grades==g,0]+pair[grades==g,1],minlength=4)
                byclass.append(dict(**identity(sid),branch=k,mode=tag,level=int(g),n=int(pcls.sum()),**dict(zip(tab,pcls))))
            if tag=='all':
                val=p@sq.SCORE/n
                for u,v in zip(sq.OBJ,val):
                    spec,=[z for z in est if z['branch']==k and z['task']==u]
                    err=float(spec['estimate'])-v
                    real.append(dict(**spec,actual=v,error=err,sq_error=err**2))
    for label,rows in [('cases',cases),('realized',real),('class',byclass),('compute',compute)]:write(folder/(label+'.csv'),rows)
    np.savez(folder/'validated.npz',**cache)
    verify=stamp(**identity(sid),chain=chain,file=digest(folder/'validated.npz'))
    sig=freeze(folder/'validated.json',verify)
    print('validated',sid,sig)
    for m in cases:print(m['branch'],m['mode'],*[round(float(m[s]),5) for s in ('x_acc','y_acc','new_acc','pred_new')],m['n01'],m['n10'])


if __name__=='__main__':
    step={'request':prepare,'commit':score,'validate':validate}[sys.argv[1]]
    for i in map(int,sys.argv[2:]):step(i)
