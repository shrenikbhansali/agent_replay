"""Commit or validate all 16 paid trajectories. Source data remain private."""
from release import *
import stats_io as io
import audit_ci
import sys,csv,math


def fresh():
    return np.full((4,N),-1,np.int16),np.full((4,N,18),np.nan,np.float32)


def receive(phase,sid,part,state,data,records,receipts,anchors=None):
    """Check an individual job, including batch order and cross-branch equality."""
    worker_name=worker(phase,sid,part)
    run,=[f.parent for f in io.RUNS.glob(worker_name+'_*/done.json')]
    report=load(run/'done.json')
    assert report['signature']==digest(snapshot(phase))
    assert load(run/'args.json')==dict(phase=phase,sid=sid,part=part,signature=report['signature'])
    for f,h in report['files'].items():assert digest(run/f)==h
    hashes=load(run/'hashes.json')
    assert hashes[NOTE.name]==digest(NOTE)
    for name,h in load(SETUP)['code'].items():assert hashes[name]==h
    receipts[run.name]=digest(run/'done.json')
    info=identifiers(sid)
    pred,raw=state
    blobs=restore(run/'measured.npz')
    measurements=[]
    used=np.zeros_like(pred,dtype=bool)
    transitions={v['slot']:v for v in report['transitions']}
    switched=set()
    exp_waves=[];expected_tokens=0;expected_padded=0
    for i,r in enumerate(report['records']):
        k=r['key'];assert k=='b'+str(i)
        slot=r['slot'];test=data['key'];idx=blobs[k+'_ix']
        truth=test[idx]
        output=blobs[k+'_pred'];scores=blobs[k+'_scores']
        assert len(idx)==len(np.unique(idx))==r['n'] and np.all((0<=idx)&(idx<N))
        assert not used[slot,idx].any()
        used[slot,idx]=True
        assert np.isfinite(scores).all() and scores.shape==(len(idx),18)
        assert np.array_equal(scores.argmax(1),output)
        assert r['model']==SNAPS[slot] and r['tokens']==int(data['length'][idx].sum())
        assert r['slots']==((len(idx)+63)//64)*64 and r['padded']==WIDTH*r['slots']
        assert r['ties']==int(((scores==scores.max(axis=1,keepdims=True)).sum(1)>1).sum())
        repeated=pred[slot,idx]>=0
        shared=np.count_nonzero(repeated)
        shared_diff=shared_flips=shared_grade=0
        if shared:
            assert slot>=2 and phase=='paid' and part==1
            prev=pred[slot,idx[repeated]]
            shared_diff=float(abs(raw[slot,idx[repeated]]-scores[repeated]).max())
            shared_flips=int(np.sum(prev!=output[repeated]))
            shared_grade=int(np.sum((prev!=truth[repeated])!=(output[repeated]!=truth[repeated])))
        for j,z in enumerate(r['checks']):
            if j==0:
                assert z['kind']=='repeat'
                ids=idx[:BLOCK][::-1]
                ref=scores[:BLOCK][::-1]
            else:
                assert j==1 and z['kind']=='cross' and anchors is not None
                ids=anchors[f's{slot}_anchor'];ref=anchors[f's{slot}_scores']
                np.testing.assert_array_equal(raw[slot,ids],ref)
            other=blobs[k+'_'+z['kind']]
            assert other.shape==ref.shape and np.isfinite(other).all()
            assert z['n']==len(ids)<=BLOCK and z['slots']==BLOCK
            assert z['padded']==WIDTH*BLOCK and z['tokens']==int(data['length'][ids].sum())
            assert z['flips']==int((other.argmax(1)!=ref.argmax(1)).sum())
            assert z['grades']==int(((other.argmax(1)!=test[ids])!=(ref.argmax(1)!=test[ids])).sum())
            assert z['diff']==float(abs(ref-other).max())
        check=r['checks']
        assert len(check)==1+int(anchors is not None and len(anchors[f's{slot}_anchor'])>0)
        record=dict(**info,phase=phase,part=part,device=report['device'],job=run.name,wave=r['wave'],
                 action=r['phase'],slot=slot,checkpoint=SNAPS[slot],shared=shared,shared_diff=shared_diff,
                 shared_flips=shared_flips,shared_grade=shared_grade,
                 **{key:r[key] for key in ['n','tokens','padded','slots','seconds','ties']},
                 setup=report['setup'] if not i else 0.,wall=report['wall'] if not i else 0.,
                 switch=transitions[slot]['elapsed'] if slot not in switched else 0.,
                 control=sum(x['n'] for x in check),control_s=sum(x['seconds'] for x in check),
                 control_padded=sum(x['padded'] for x in check),flips=sum(x['flips'] for x in check),
                 grades=sum(x['grades'] for x in check),maxdiff=max(x['diff'] for x in check))
        if record['grades'] or shared_grade:
            print('grade disagreement',record,flush=True)
            raise ValueError('Repeated positions disagree, use an observed-outcome analysis')
        records.append(record)
        expected_tokens+=r['tokens']+sum(x['tokens'] for x in check)
        expected_padded+=r['padded']+record['control_padded']
        if slot in switched:assert measurements[-1]['slot']==slot
        switched.add(slot)
        pred[slot,idx]=output;raw[slot,idx]=scores
        measurements.append(dict(phase=r['phase'],wave=r['wave'],slot=slot,idx=idx,errors=(output!=truth)))
        if r['wave']==len(exp_waves)+1:
            file=f"wave_{r['wave']}.npz"
            plan=restore(run/file,report['files'][file])
            exp_waves.append((plan['idx'],list(plan['slots'])))
        order,columns=exp_waves[-1]
        assert r['wave']==len(exp_waves) and np.array_equal(order,idx) and columns.pop(0)==slot
    assert all(not columns for _,columns in exp_waves)
    assert switched==transitions.keys()
    assert expected_tokens==report['counts']['eval'] and expected_padded==report['counts']['eval_padded']
    if phase=='validation':
        for slot in range(2*part,2*part+2):
            req=anchors[f's{slot}']
            assert np.array_equal(used[slot].nonzero()[0],np.sort(req))
            if len(req):
                got,=[v for v in measurements if v['slot']==slot]
                assert np.array_equal(req,got['idx'])
    return measurements,report['ans']


def replay(sid,b,measurements,answer):
    """Use integer instructions in 88 directly. Both sets of calls are replayed."""
    rng=np.random.default_rng([SEED,1,sid,b])
    order=rng.permutation(N);calls=list(measurements)
    trace=[]
    def y(phase,start,stop):
        r=calls.pop(0)
        assert r['phase']==phase and r['slot']==b and r['wave']==len(trace)+1
        assert np.array_equal(r['idx'],order[start:stop])
        trace.append((pf.Request(phase,r['idx'],np.empty(0,int)),r['errors'],np.empty((2,0),bool)))
        return r['errors']
    pilot=y('pilot',0,6250);H=int(pilot.sum())
    bands=[(0,256),(2,512),(6,1024),(17,2048),(43,4096),(110,8192),(250,16384),(6250,43750)]
    L=next(d for k,d in bands if H<=k)
    if H<=250:
        pre=np.r_[pilot,y('extend',6250,N-L)]
        c=int(pre.sum())
        extra=math.isqrt(25000*L**2*c)//(8*N)
        maxj=min(L//4,c+1+c*L//(N-L)+extra)
    else:
        pre=pilot
        c=H
        q=min(2*c,6250)
        maxj=-((-25000*q)//(6250+q))
    h=2*maxj
    late=y('screen',N-L,N-h)
    hits=np.flatnonzero(np.r_[pre,late]);C=len(hits)
    j=min(C,maxj)
    rates=np.zeros(2)
    if j:
        ix=hits if j==C else rng.choice(hits,j,False)
        assert len(calls)==2
        for i,r in enumerate(calls):
            assert r['phase']=='verify' and r['slot']==2+i and r['wave']==len(trace)+1
            assert np.array_equal(r['idx'],order[ix])
        req=pf.Request('verify',np.empty(0,int),order[ix])
        errors=np.vstack([v['errors'] for v in calls])
        trace.append((req,np.empty(0,bool),errors))
        rate=np.where(ix<N-L,1.,L/(L-h))
        rates=(~errors)@rate*(C/(j*N))
    else:assert not calls and C==0
    params=dict(rounds=len(trace),cost=N-h+2*j,H=H,L=L,c=c,h=h,C=C,j=j,current=N-h)
    assert len(trace)<=4 and params['cost']<=N and sum(len(v['idx']) for v in measurements)==params['cost']
    for key,v in params.items():assert v==answer[key],(key,v,answer)
    np.testing.assert_allclose(rates,answer['est'],rtol=1.e-10,atol=1.e-14)
    meta=dict(**identifiers(sid),branch=b,update=SNAPS[b])
    paid=dict(**meta,n=N,**params,left=N-params['cost'],sparse=int(H<=250),
              t1=answer['est'][0],t2=answer['est'][1])
    bands=[]
    for name,delta in [('marginal',.05),('pair',.05),('study',.05/16)]:
        for q in [0,1]:
            pos=[q] if name=='marginal' else [0,1]
            ci=audit_ci.bands(N,trace,'four-sparse',delta,pos)
            lo,hi=ci[pos.index(q)]
            bands.append(dict(**meta,side=q+1,level=name,lo=lo,hi=hi,lo_y=ci[-1,0],hi_y=ci[-1,1],
                     estimate=answer['est'][q],width=(hi-lo)/N))
    return paid,bands


def heldout(state,sid):
    pred,raw=state
    queue={};counts=[]
    for slot in range(4):
        ids=np.flatnonzero(pred[slot]<0)
        control=np.flatnonzero(pred[slot]>=0)[:48]
        queue[f's{slot}']=ids;counts.append(len(ids))
        queue[f's{slot}_anchor']=control
        queue[f's{slot}_scores']=raw[slot,control]
    return queue,counts


def commit(values):
    for name,rows in values.items():
        file=BASE/(name+'.csv')
        with file.open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader();w.writerows(rows)
        io.write(f'release/{name}.csv',rows)
    return {name:digest(BASE/(name+'.csv')) for name in values}


def run(validate=False):
    decisions()
    setup=load(SETUP)
    assert setup['decision']==digest(NOTE) and setup['seal']==digest(ROOT/'src/release_seal.py')
    save=dict(code=digest(__file__),setup=digest(SETUP),requests={},receipts={})
    if validate:
        locked=load(COMMIT)
        assert locked['code']==save['code'] and locked['setup']==save['setup']
    data={t:taskdata(t) for t in range(2)}
    records=[];paid=[];bands=[];states={};alloc={}
    for sid,(t,model,seed) in enumerate(STREAMS):
        st=fresh()
        states[sid]=st
        for branch in (0,1):
            measures,ans=receive('paid',sid,branch,st,data[t],records,save['receipts'])
            result,ci=replay(sid,branch,measures,ans)
            paid.append(result);bands+=ci
            print('frozen',sid,branch,ans)
        req,count=heldout(st,sid)
        path=BASE/f'check_{sid}.npz'
        if not validate:
            with path.open('xb') as f:np.savez(f,**req)
        else:
            stored=restore(path,locked['requests'][str(sid)]['sha'])
            for k,m in req.items():np.testing.assert_array_equal(m,stored[k])
        save['requests'][str(sid)]=dict(count=count,sha=digest(path))
        alloc[sid]=req
    assert sum(v['n'] for v in records)==sum(v['cost'] for v in paid)
    values=dict(paid=paid,bands=bands,acquisition=records.copy())
    if not validate:
        save.update(commit(values))
        print('committed',stamp(COMMIT,save));return
    for k,v in save.items():assert locked[k]==v
    for key,rows in values.items():
        path=BASE/(key+'.csv')
        assert digest(path)==locked[key]
        assert io.csv_rows(path)==[{k:str(v) for k,v in r.items()} for r in rows]
    receipts={}
    cases=[];outputs={};earlier={};repeated=[]
    for sid,(t,model,seed) in enumerate(STREAMS):
        st=states[sid]
        for part in (0,1):
            receive('validation',sid,part,st,data[t],records,receipts,alloc[sid])
        pred,raw=st
        assert np.all(pred>=0) and np.isfinite(raw).all()
        # Same zero-update model, even if the seed defining the initial A differs.
        ident=(t,model)
        key=data[t]['key']
        if ident in earlier:
            old,old_raw=earlier[ident]
            r=dict(**identifiers(sid),n=N,choices=int((pred[2]!=old).sum()),
                   grades=int(((pred[2]!=key)!=(old!=key)).sum()),diff=float(abs(raw[2]-old_raw).max()))
            print('shared cold',r)
            repeated.append(r)
            assert r['grades']==0
        else:earlier[ident]=(pred[2],raw[2])
        bits=(pred!=key).astype(np.int8)
        outputs[f'errors_{sid}']=bits;outputs[f'pred_{sid}']=pred;outputs[f'logits_{sid}']=raw
        a,b=bits[2:]
        for i in range(2):
            row=paid[2*sid+i]
            assert row['sid']==sid and row['branch']==i
            y=bits[i]
            counts=np.bincount(y+4*a+2*b,minlength=8)
            rec=dict(**row,**{f'n{v:03b}':int(q) for v,q in enumerate(counts)},m=int(y.sum()))
            for j,x in enumerate((a,b),1):
                T=int((y*(1-x)).sum());U=int((x*(1-y)).sum())
                assert T-U==int(y.sum()-x.sum())
                rec['m'+str(j)]=int(x.sum())
                rec['T'+str(j)]=T;rec['U'+str(j)]=U
                rec['error'+str(j)]=rec['t'+str(j)]-T/N
            cases.append(rec)
            print('truth',sid,i,rec['m'],rec['T1'],rec['T2'])
    assert sum(r['n']-r['shared'] for r in records)==len(STREAMS)*N*4
    for test in bands:
        cell=cases[2*test['sid']+test['branch']]
        T=cell['T'+str(test['side'])]
        test.update(T=T,covered=int(test['lo']<=T<=test['hi']),m_covered=int(test['lo_y']<=cell['m']<=test['hi_y']))
    full=BASE/'full.npz'
    with full.open('xb') as f:np.savez(f,**outputs)
    info=dict(receipts=receipts,commit=digest(COMMIT),full=digest(full))
    for name,rows in dict(cases=cases,compute=records,intervals=bands,cold=repeated).items():
        io.write(f'release/{name}.csv',rows)
        info[name]=digest(RESULT/(name+'.csv'))
    print('verified',stamp(BASE/'valid.json',info))


if __name__=='__main__':
    assert sys.argv[1] in ('paid','validation')
    run(sys.argv[1]=='validation')
