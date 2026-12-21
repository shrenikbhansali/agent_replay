"""Prepare, commit and verify XNLI audits in separate invocations.

Local, timestamped, SHA-256 checks. No external preregistration. A paid
trajectory never uses grades requested by another method or a validation
worker. The union used to plan validation is built after that replay.
"""
from xn import *
from fractions import Fraction as F
import xn_method as xm
import stopped_ci as ci
import stats_io as io
import sys,csv,itertools


def write(tag,rows):io.write('xnli/'+tag+'.csv',rows)
def read(tag):return io.csv_rows(REPORT/(tag+'.csv'))
def table_hash(tag):return digest(REPORT/(tag+'.csv'))
def files(tags):return {k:table_hash(k) for k in tags}


def launch():
    check_plan()
    prepared=load(PREP)
    assert digest(PLAN)==prepared['plan']
    for name,want in prepared['preparation'].items():assert digest(ROOT/'src'/name)==want
    for task in (0,1):
        data=inputs(task);y=labels(task)
        assert data['x'].shape==(N,WIDTH) and data['lens'].max()<=WIDTH
        assert y.shape==(N,) and y.min()==0 and y.max()==len(LABELS[task])-1
        for size in (1,7,13):
            for model in names(size):
                m=ROOT/'env'/(model+'.json')
                assert digest(m)==prepared['models'][model]
                assert all((ROOT/'models'/model/k).stat().st_size==v['bytes'] for k,v in load(m)['files'].items())
    code={f:digest(ROOT/'src'/f) for f in CODE}
    print(stamp(SETUP,dict(plan=digest(PLAN),prep=digest(PREP),code=code,models=prepared['models'],
        library=digest(ci.stop_ci.LIB),streams=[identifier(i) for i in range(len(STREAMS))],
        orders=[order_hash(order(i)) for i in range(len(STREAMS))],arms=ARMS)))


def names_of_counts():
    # Old profile codes record correctness on hits, X1 then X2.
    return (['t1','t2']+[f'{lang}_t{i}' for lang in LANGS for i in (1,2)]
            +[f'{lang}_{genre}_{bits:02b}' for lang in LANGS for genre in GENRES for bits in range(4)])


def counts(meta,idx,marks):
    """Evaluate the whole menu on the *same* verified sample."""
    assert marks.shape==(2,len(idx)) and marks.dtype==bool
    lang=meta['lang'][idx].astype(int)
    genre=meta['genre'][idx].astype(int)
    raw=2*marks[0]+marks[1]
    cells=np.bincount((lang*10+genre)*4+raw,minlength=400).reshape(10,10,4)
    local=np.column_stack([cells[:,:,2:].sum((1,2)),cells[:,:,1::2].sum((1,2))])
    assert int(cells.sum())==len(idx)
    np.testing.assert_array_equal(local.sum(0),marks.sum(1))
    return list(map(int,np.r_[local.sum(0),local.ravel(),cells.ravel()]))


def forecasts(sid,part,rec,tallies):
    q=F(*rec['q']);d=F(*rec['offset'])
    j=rec['samples']
    who=dict(**identifier(sid),method=ARMS[part])
    details=rec['parameters']
    names=names_of_counts()
    assert len(names)==len(tallies)==422 and tallies[:2]==rec['successes']
    if part==1:
        study=ci.Study(*(details[k] for k in ('p','H','c','C')),tuple(tallies))
        assert study.j==j and F(*study.score)==q
        inv=ci.Inversion(study)
        simultaneous=inv.intervals(F(1,20*len(STREAMS)))
        marginal=[inv.intervals(sides=(i,)) for i in (0,1)]
    else:simultaneous=marginal=None
    rows=[]
    for i,name in enumerate(names):
        base=q*tallies[i]/max(1,j)
        value=base+(d if i<2 else 0)
        if i<2:assert value==F(*rec['estimate'][i])
        z=dict(**who,query=name,seen=tallies[i],base=str(base),point=str(value),estimate=float(value))
        if simultaneous is not None:
            z.update(lo=simultaneous[i][0],hi=simultaneous[i][1])
            if i<2:z.update(low=marginal[i][0][0],high=marginal[i][0][1])
        rows.append(z)
    diff=F(rows[0]['point'])-F(rows[1]['point'])
    assert diff==q*(tallies[0]-tallies[1])/max(1,j)
    rows.append(dict(**who,query='t1-t2',seen=tallies[0]-tallies[1],base=str(diff),point=str(diff),estimate=float(diff)))
    rows.append(dict(**who,query='m',seen=j,base=str(q),point=str(q),estimate=float(q)))
    if simultaneous is not None:
        rows[-2].update(lo=rows[0]['lo']-rows[1]['hi'],hi=rows[0]['hi']-rows[1]['lo'])
        rows[-1].update(lo=simultaneous[-1][0],hi=simultaneous[-1][1],low=marginal[0][-1][0],high=marginal[0][-1][1])
    return rows


def empty(task):return np.full((3,N,len(LABELS[task])),np.nan,np.float32)
def exposed(data):return np.isfinite(data[:,:,0])


def compare(a,b,y):
    assert a.shape==b.shape and a.shape[0]==len(y)
    if not len(y):return dict(n=0,flips=0,grades=0,maxdiff=0.)
    u=a.argmax(1);v=b.argmax(1)
    return dict(n=len(y),flips=int((u!=v).sum()),grades=int(((u!=y)!=(v!=y)).sum()),maxdiff=float(abs(a-b).max()))


def receive(sid,phase,part,meta,y,signature,pinned=None):
    key=label(phase,sid,part)
    roots=[p for p in (ROOT/'runs').glob(key+'_*') if (p/'done.json').is_file()]
    if pinned:roots=[p for p in roots if p.name==pinned['run']]
    assert len(roots)==1,(key,roots)
    path=roots[0]
    done=load(path/'done.json')
    proof=dict(run=path.name,hash=digest(path/'done.json'))
    if pinned:assert proof==pinned
    assert path.name==f"{key}_{done['job']}"
    assert done['launch']==digest(SETUP) and done['signature']==signature
    assert (done['sid'],done['phase'],done['part'])==(sid,phase,part)
    assert gpu(sid) in done['device'].lower()
    for file,h in done['files'].items():assert digest(path/file)==h
    source=load(path/'hashes.json')
    assert source[PLAN.name]==digest(PLAN)
    for file in CODE:assert source[file]==digest(ROOT/'src'/file)
    request=None
    if phase=='validation':
        info=load(COMMIT)['validation'][f'{sid}_{part}']
        request=restore(validation(sid,part),info['file'])
    measured=restore(path/'data.npz')
    size,task=STREAMS[sid]
    scores=empty(task);events=[];bought=[]
    orderlog=[];blocks=iter(done['blocks']);cost=0
    for wave,w in enumerate(done['waves'],1):
        r=restore(path/w['name'])
        assert set(r)==set(w['indices'])
        ix={int(name[1:]):arr for name,arr in r.items()}
        assert all(w['indices'][k]==order_hash(v) for k,v in r.items())
        orderlog.append((w['phase'],ix))
        for slot,idx in sorted(ix.items()):
            a=next(blocks);b=a['key']
            assert (a['phase'],a['slot'],a['wave'])==(w['phase'],slot,wave)
            assert len(idx) and idx.min()>=0 and idx.max()<N and len(np.unique(idx))==len(idx)
            assert not np.isfinite(scores[slot,idx]).any()
            np.testing.assert_array_equal(idx,measured[b+'idx'])
            if request is not None:
                assert part==slot and len(done['waves'])==1
                np.testing.assert_array_equal(idx,request['idx'])
            data=measured[b+'score'];assert np.isfinite(data).all()
            np.testing.assert_array_equal(data.argmax(1),measured[b+'pred'])
            scores[slot,idx]=data;cost+=len(idx)
            row=dict(**identifier(sid),phase=phase,part=part,run=path.name,device=done['device'],
                    slot=slot,wave=wave,action=w['phase'],n=0,tokens=0,slots=0,padded=0,ties=0,seconds=0,
                    control=0,control_padded=0,control_s=0,flips=0,grades=0,maxdiff=0.,
                    loads=0,wall=0.,peak=done['peak'])
            def check(ent,ix,z):
                slots=(len(ix)+BATCH-1)//BATCH*BATCH
                assert ent['n']==len(ix) and ent['slots']==slots and ent['padded']==WIDTH*slots
                assert ent['tokens']==meta['lens'][ix].sum() and ent['seconds']>=0
                assert ent['ties']==((z==z.max(axis=1,keepdims=True)).sum(1)>1).sum()
            check(a,idx,data)
            for k in ('n','tokens','slots','padded','ties','seconds'):row[k]=a[k]
            expected=[]
            if slot not in bought:
                bought.append(slot)
                keep=np.arange(min(BATCH,len(idx)))[::-1]
                expected.append(('repeat',idx[keep],data[keep]))
            if request is not None and len(request['anchor']):
                expected.append(('anchor',request['anchor'],request['scores']))
            assert len(a['checks'])==len(expected)
            for observed,(name,ix0,ref) in zip(a['checks'],expected):
                assert observed['kind']==name
                got=measured[b+name]
                check(observed,ix0,got)
                diff=compare(got,ref,y[ix0])
                for k,v in diff.items():assert v==observed[k]
                row['control']+=len(ix0);row['control_padded']+=observed['padded']
                row['control_s']+=observed['seconds']
                for k in ('flips','grades'):row[k]+=diff[k]
                row['maxdiff']=max(row['maxdiff'],diff['maxdiff'])
            events.append(row)
    assert next(blocks,None) is None
    assert [r['slot'] for r in done['loads']]==bought==sorted(set(bought))
    assert all(r['model']==names(size)[r['slot']] for r in done['loads'])
    events[0].update(wall=done['wall'],loads=sum(r['elapsed']for r in done['loads']))
    assert cost==int(exposed(scores).sum())<=N
    if phase=='paid':
        # Replay only on the scores purchased by this exact arm.
        it=iter(orderlog);checks=[]
        def replay(req):
            phase,got=next(it)
            assert phase==req.phase
            expect={0:req.current,1:req.previous,2:req.previous}
            assert set(got)=={k for k,v in expect.items() if len(v)}
            for k,v in got.items():np.testing.assert_array_equal(v,expect[k])
            a=req.current;b=req.previous
            if len(b):checks.extend(b)
            return scores[0,a].argmax(1)!=y[a],scores[1:,b].argmax(2)!=y[b]
        rec=xm.masks(sid,part,replay)
        assert rec==done['ans'] and rec['cost']==cost and next(it,None) is None
        ix=np.asarray(checks,np.int64)
        assert (scores[0,ix].argmax(1)!=y[ix]).all()
        tallies=counts(meta,ix,scores[1:,ix].argmax(2)==y[ix])
        return proof,scores,events,rec,tallies
    assert done['ans'] is None
    return proof,scores,events,None,None

def locked():
    check_plan()
    cfg=load(SETUP)
    assert cfg['plan']==digest(PLAN) and cfg['prep']==digest(PREP)
    assert cfg['library']==digest(ci.stop_ci.LIB)
    assert cfg['arms']==list(ARMS)
    for k in CODE:assert cfg['code'][k]==digest(ROOT/'src'/k)
    for i in range(len(STREAMS)):assert order_hash(order(i))==cfg['orders'][i]
    return digest(SETUP)


def union(sid,sig,inputs0,y,pins=None,with_ci=True):
    task=STREAMS[sid][1];rows=[];overlap=[];proofs={};receipts=[]
    arms=[];table=empty(task)
    for part in range(len(ARMS)):
        key=f'{sid}_{part}'
        proof,data,events,rec,obs=receive(sid,'paid',part,inputs0,y,sig,pins[key] if pins else None)
        receipts+=events;proofs[key]=proof
        if with_ci:rows+=forecasts(sid,part,rec,obs)
        for j,other in enumerate(arms):
            for slot in range(3):
                both=exposed(data)[slot]&exposed(other)[slot]
                vals=compare(data[slot,both],other[slot,both],y[both])
                overlap.append(dict(**identifier(sid),arm1=ARMS[j],arm2=ARMS[part],slot=slot,**vals))
        new=exposed(data)&~exposed(table)
        table[new]=data[new]
        arms.append(data)
    return table,rows,overlap,receipts,proofs


def commit():
    assert not COMMIT.exists()
    sig=locked()
    paid=[];shared=[];costs=[];proofs={};validation_requests={}
    for sid,(size,task) in enumerate(STREAMS):
        meta=inputs(task);y=labels(task)
        scores,rows,overlap,receipts,records=union(sid,sig,meta,y)
        proofs.update(records);paid+=rows;shared+=overlap;costs+=receipts
        for slot in range(3):
            rng=np.random.default_rng([SEED,3,sid,slot])
            seen=exposed(scores)[slot]
            missing=rng.permutation(np.flatnonzero(~seen))
            anchors=rng.permutation(np.flatnonzero(seen))[:128]
            path=validation(sid,slot)
            SHA=save(path,idx=missing,anchor=anchors,scores=scores[slot,anchors])
            validation_requests[f'{sid}_{slot}']=dict(n=len(missing),file=SHA,anchors=len(anchors))
        print('paid',sid,len(rows),sum(r['n'] for r in receipts),int(exposed(scores).sum()))
    assert len(paid)==6*4*424
    write('paid',paid);write('overlap',shared);write('billing',costs)
    flips=sum(r['grades'] for r in shared+costs)
    assert not flips,('paid grades changed',flips)
    print(stamp(COMMIT,dict(launch=sig,paid=table_hash('paid'),files=files(('paid','overlap','billing')),
                          validation=validation_requests,receipts=proofs)))


def validate():
    assert not FINISHED.exists()
    sig=locked();seal=digest(COMMIT);state=load(COMMIT)
    assert state['launch']==sig and state['files']==files(state['files'])
    forecasts_paid=read('paid')
    rows=[];tables=[];measurements=[];proofs={};views={};collected=[]
    for sid,(size,task) in enumerate(STREAMS):
        meta=inputs(task);y=labels(task)
        scores,pts,overlap,receipts,pinned=union(sid,sig,meta,y,state['receipts'])
        measurements+=receipts;collected+=pts
        assert pinned=={k:state['receipts'][k] for k in pinned}
        for slot in range(3):
            key=f'{sid}_{slot}'
            request=state['validation'][key]
            need=~exposed(scores)[slot]
            assert int(need.sum())==request['n']
            if not request['n']:continue
            proof,arr,events,_,_=receive(sid,'validation',slot,meta,y,seal)
            np.testing.assert_array_equal(exposed(arr)[slot],need)
            assert int(exposed(arr).sum())==request['n']
            anchor=restore(validation(sid,slot),request['file'])
            np.testing.assert_array_equal(scores[slot,anchor['anchor']],anchor['scores'])
            measurements+=events;proofs[key]=proof
            scores[slot,need]=arr[slot,need]
        assert np.isfinite(scores).all()
        bits=scores.argmax(2)!=y
        views[f'bit{sid}']=bits
        hits=np.flatnonzero(bits[0]);marks=~bits[1:,hits]
        truth=counts(meta,hits,marks)
        t1,t2=truth[:2];truth.extend([t1-t2,len(hits)])
        target=dict(zip(names_of_counts()+['t1-t2','m'],truth))
        for p in pts:
            value=target[p['query']]
            row=dict(**p,truth=value,error=p['estimate']-value)
            if 'lo' in p:row['covered']=int(p['lo']<=value<=p['hi'])
            if 'low' in p:row['marginal']=int(p['low']<=value<=p['high'])
            rows.append(row)
        cnt=np.bincount(bits[0]+4*bits[1]+2*bits[2],minlength=8)
        rec=dict(**identifier(sid),n=N,m=len(hits),m1=int(bits[1].sum()),m2=int(bits[2].sum()),
                 T1=t1,T2=t2,U1=int((~bits[0]&bits[1]).sum()),U2=int((~bits[0]&bits[2]).sum()),
                 **{f'n{i:03b}':int(v) for i,v in enumerate(cnt)})
        assert all(rec['m']-rec[f'm{i}']==rec[f'T{i}']-rec[f'U{i}'] for i in (1,2))
        tables.append(rec)
        print('truth',sid,len(hits),t1,t2)
    assert len(collected)==len(forecasts_paid)
    for x,y in zip(collected,forecasts_paid):
        assert all(y.get(k)==str(v) for k,v in x.items()) and all(k in x or v=='' for k,v in y.items())
    views_hash=save(BASE/'views.npz',**views)
    write('answers',rows);write('cases',tables);write('compute',measurements)
    flips=sum(a['grades'] for a in measurements)
    print('changed on repeat',flips)
    print(stamp(FINISHED,dict(commit=seal,receipts=proofs,views=views_hash,files=files(('cases','answers','compute')),changed=flips)))


if __name__=='__main__':
    {'launch':launch,'commit':commit,'validate':validate}[sys.argv[1]]()
