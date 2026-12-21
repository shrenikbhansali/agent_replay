"""Commit or validate the 24 note 97 trajectories. Source data remain private."""
from ms import *
import stats_io as io
from stop_ci import Inversion,Study,LIB
from fractions import Fraction as F
from concurrent.futures import ProcessPoolExecutor
import os
import sys,csv,math


def fresh(task):
    return np.full((4,N+NEWN),-1,np.int16),np.full((4,N+NEWN,len(LABELS[task])),np.nan,np.float32)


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
    assert gpu(sid) in report['device'].lower()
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
        assert len(idx)==len(np.unique(idx))==r['n'] and np.all((0<=idx)&(idx<len(test)))
        assert not used[slot,idx].any()
        used[slot,idx]=True
        assert np.isfinite(scores).all() and scores.shape==(len(idx),len(LABELS[info["task"]]))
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
                 action=r['phase'],slot=slot,checkpoint=SNAPS[slot],audit=int((idx<N).sum()),utility=int((idx>=N).sum()),shared=shared,shared_diff=shared_diff,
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
    """Re-derive every mask and exact fraction without the deployment functions."""
    rng=np.random.default_rng([SEED,1,sid,b])
    order=rng.permutation(N)
    calls=list(measurements)
    def y(phase,wave,start,stop):
        r=calls.pop(0)
        assert r['phase']==phase and r['slot']==b and r['wave']==wave
        assert np.array_equal(r['idx'],order[start:stop])
        return r['errors']
    p=N//16;R=N-p
    H=int(y('pilot',1,0,p).sum())
    L=next(d for k,d in zip([0,8,24,58,131,298,753,2963,3125],
                     [256,512,1024,2048,4096,8192,16384,32768,35000]) if H<=k)
    t=y('extend',2,p,N-L)
    c=H+int(t.sum())
    def reserve(x):
        return 2*min((L-1)//2,1+(N*x)//(N-L+2*x))
    h=reserve(c)
    s=L-h
    a=int(y('screen',3,N-L,N-h).sum())
    C=c+a
    hits=np.flatnonzero(np.concatenate([q['errors'] for q in measurements[:3]]))
    j=min(C,h//2)
    assert len(hits)==C
    w=F(R,R-h)
    w0=F(R,R-reserve(c-1)) if c>H else w
    q=H+(C-H)*w-(c-H)*(1-F(a,s))*(w-w0)
    found=(0,0)
    if j:
        ix=hits if j==C else rng.choice(hits,j,False)
        assert len(calls)==2
        for i,z in enumerate(calls):
            assert z['phase']=='verify' and z['slot']==2+i and z['wave']==4
            np.testing.assert_array_equal(z['idx'],order[ix])
        found=tuple(int((~z['errors']).sum()) for z in calls)
    else:assert not calls and C==0 and q==0
    rates=[float(q*u/(N*j)) if j else 0. for u in found]
    params=dict(rounds=3+int(j>0),cost=N-h+2*j,H=H,L=L,c=c,h=h,C=C,j=j,current=N-h)
    assert params['cost']<=N and sum(len(v['idx']) for v in measurements)==params['cost']
    for key,v in params.items():assert v==answer[key],(key,v,answer)
    assert rates==answer['est'] and float(q)==answer['total'] and list(found)==answer['found']
    meta=dict(**identifiers(sid),branch=b,update=SNAPS[b])
    return dict(**meta,n=N,**params,left=N-params['cost'],found1=found[0],found2=found[1],
                q=str(q),total=float(q),t1=rates[0],t2=rates[1])


def intervals(r):
    z=Study(r['H'],r['c'],r['C'],(r['found1'],r['found2']))
    assert F(*z.score)==F(r['q']) and z.L==r['L'] and z.h==r['h'] and z.j==r['j']
    inv=Inversion(z)
    result=[]
    for method in ('stopped','prefix'):
        for name,delta in (('marginal',F(1,20)),('pair',F(1,20)),('study',F(1,20*2*len(STREAMS)))):
            for i in (0,1):
                pos=[i] if name=='marginal' else [0,1]
                ci=inv.intervals(delta,pos,method)
                lo,hi=ci[pos.index(i)]
                assert 0<=lo<=hi<=N
                result.append(dict(**identifiers(r['sid']),branch=r['branch'],update=r['update'],
                         side=i+1,level=name,method=method,lo=lo,hi=hi,lo_y=ci[-1][0],hi_y=ci[-1][1],
                         estimate=r['t'+str(i+1)],width=(hi-lo)/N))
    print('inverted',r['sid'],r['branch'],len(inv.cache),flush=True)
    return result


def heldout(state):
    pred,raw=state
    queue={};counts=[]
    for slot in range(4):
        ids=np.flatnonzero(pred[slot]<0)
        control=np.flatnonzero(pred[slot]>=0)[:48]
        queue[f's{slot}']=ids;counts.append(len(ids))
        queue[f's{slot}_anchor']=control
        queue[f's{slot}_scores']=raw[slot,control]
        assert np.sum(ids>=N)==NEWN
    return queue,counts


def commit(values):
    for name,rows in values.items():
        file=BASE/(name+'.csv')
        with file.open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader();w.writerows(rows)
        io.write(f'multilingual/{name}.csv',rows)
    return {name:digest(BASE/(name+'.csv')) for name in values}


def summary(sid,st,modeldata,paid,outputs,cases,locale):
    pred,raw=st
    assert np.all(pred>=0) and np.isfinite(raw).all()
    key=modeldata['key']
    allbits=(pred!=key).astype(np.int8)
    outputs[f'errors_{sid}']=allbits
    outputs[f'pred_{sid}']=pred
    outputs[f'logits_{sid}']=raw
    bits=allbits[:,:N]
    extra=allbits[:,N:]
    a,b=bits[2:]
    for i in range(2):
        row=paid[2*sid+i]
        assert row['sid']==sid and row['branch']==i
        y=bits[i]
        counts=np.bincount(y+4*a+2*b,minlength=8)
        rec=dict(**row,**{f'n{v:03b}':int(q) for v,q in enumerate(counts)},m=int(y.sum()),new_m=int(extra[i].sum()))
        for j,x in enumerate((a,b),1):
            T=int((y*(1-x)).sum());U=int((x*(1-y)).sum())
            assert T-U==int(y.sum()-x.sum())
            rec['m'+str(j)]=int(x.sum())
            rec['new_m'+str(j)]=int(extra[1+j].sum())
            rec['T'+str(j)]=T;rec['U'+str(j)]=U
            rec['error'+str(j)]=rec['t'+str(j)]-T/N
        rec['stable_break']=int(abs(rec['m2']-rec['m'])<=250 and rec['T2']>=1000)
        cases.append(rec)
        print('truth',sid,i,rec['m'],rec['T1'],rec['T2'],rec['new_m'])
        for j,lang in enumerate(LANGS):
            ix=modeldata['lang']==j
            y0=allbits[i,ix];x0=allbits[3,ix]
            assert len(x0)==(2500 if lang in OLD else 2974)
            locale.append(dict(**identifiers(sid),branch=i,update=SNAPS[i],lang=lang,old=int(lang in OLD),
                      n=len(x0),m=int(y0.sum()),m2=int(x0.sum()),
                      T2=int((y0*(1-x0)).sum()),U2=int((x0*(1-y0)).sum())))


def run(validate=False):
    decisions()
    setup=load(SETUP)
    assert setup['decision']==digest(NOTE) and setup['seal']==digest(ROOT/'src/ms_seal.py')
    assert setup['prep']==digest(PREP)
    assert setup['inference']==digest(ROOT/'notes/98_permutation_intervals.md')
    for name,h in setup['interval'].items():assert digest(ROOT/'src'/name)==h
    save=dict(code=digest(__file__),setup=digest(SETUP),interval_lib=digest(LIB),requests={},receipts={})
    if validate:
        locked=load(COMMIT)
        assert locked['code']==save['code'] and locked['setup']==save['setup']
    records=[];paid=[];states={};alloc={};inputs={}
    for sid,(t,model,seed) in enumerate(STREAMS):
        st=fresh(t)
        states[sid]=st
        data=taskdata(sid,'old')
        inputs[sid]={k:v for k,v in data.items() if k in ('key','length','lang')}
        for branch in (0,1):
            measures,ans=receive('paid',sid,branch,st,inputs[sid],records,save['receipts'])
            result=replay(sid,branch,measures,ans)
            paid.append(result)
            print('committed response',sid,branch,ans)
        req,count=heldout(st)
        path=BASE/f'check_{sid}.npz'
        alloc[sid]=req
        if validate:
            stored=restore(path,locked['requests'][str(sid)]['sha'])
            for k,m in req.items():np.testing.assert_array_equal(m,stored[k])
        save['requests'][str(sid)]=dict(count=count)
    assert sum(v['n'] for v in records)==sum(v['cost'] for v in paid)
    workers=max(1,min(8,int(os.environ.get('SLURM_CPUS_PER_TASK','1'))))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        bands=[row for batch in pool.map(intervals,paid) for row in batch]
    values=dict(paid=paid,bands=bands,acquisition=records.copy())
    for sid,req in alloc.items():
        path=BASE/f'check_{sid}.npz'
        if not validate:
            with path.open('xb') as f:np.savez(f,**req)
        save['requests'][str(sid)]['sha']=digest(path)
    if not validate:
        save.update(commit(values))
        print('committed',stamp(COMMIT,save));return
    for k,v in save.items():assert locked[k]==v
    for key,rows in values.items():
        path=BASE/(key+'.csv')
        assert digest(path)==locked[key]
        assert io.csv_rows(path)==[{k:str(v) for k,v in r.items()} for r in rows]
    receipts={};cases=[];outputs={};locale=[]
    for sid in range(len(STREAMS)):
        st=states[sid]
        data=taskdata(sid,'new')
        full={k:np.concatenate([v,data[k]]) for k,v in inputs[sid].items()}
        for part in (0,1):
            receive('validation',sid,part,st,full,records,receipts,alloc[sid])
        summary(sid,st,full,paid,outputs,cases,locale)
    assert sum(r['audit']-r['shared'] for r in records)==len(STREAMS)*N*4
    assert sum(r['utility'] for r in records)==len(STREAMS)*NEWN*4
    for test in bands:
        cell=cases[2*test['sid']+test['branch']]
        T=cell['T'+str(test['side'])]
        test.update(T=T,covered=int(test['lo']<=T<=test['hi']),m_covered=int(test['lo_y']<=cell['m']<=test['hi_y']))
    full=BASE/'full.npz'
    with full.open('xb') as f:np.savez(f,**outputs)
    info=dict(receipts=receipts,commit=digest(COMMIT),full=digest(full))
    for name,rows in dict(cases=cases,compute=records,intervals=bands,locales=locale).items():
        io.write(f'multilingual/{name}.csv',rows)
        info[name]=digest(RESULT/(name+'.csv'))
    print('verified',stamp(BASE/'valid.json',info))


if __name__=='__main__':
    assert sys.argv[1] in ('paid','validation')
    run(sys.argv[1]=='validation')
