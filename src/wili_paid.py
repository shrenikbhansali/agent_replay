"""Derive finite-population intervals strictly from signed paid WiLI calls."""
from wili import *
import stats_io as io
import wili_stage as stage
import batches
import audit_ci


def recover():
    prices=stage.check()
    _,token=data()
    state=stage.fresh()
    key=restore(BASE/'keys.npz',load(BASE/'inputs.json')['keys'])['y']
    receipts={};compute=[]
    for wave in range(1,6):
        requested,obj=stage.query(wave,prices,state,key)
        obj['receipts']=receipts.copy()
        stage.confirm(wave,obj,requested)
        if wave==5:break
        stage.collect(wave,state,token,prices,requested,obj,receipts,compute)
    bits=np.where(state['pred']<0,-1,state['pred']!=key)
    return bits,prices,obj


def physical(bits,task,prices,est):
    """An independent local check of the request protocol."""
    assert bits.shape==(3,N)
    trace=[]
    gen=batches.requests(N,prices[1:],np.random.default_rng([SEED,3,task]))
    mask=np.zeros_like(bits,dtype=bool)
    try:
        request=next(gen)
        while True:
            a,b=request.current,request.previous
            assert not mask[0,a].any() and not mask[1:,b].any()
            mask[0,a]=True;mask[1:,b]=True
            y=bits[0,a];x=bits[1:,b]
            assert np.all(y>=0) and np.all(x>=0)
            trace.append((request,y,x))
            request=gen.send((y,x))
    except StopIteration as stop:
        r=stop.value
    assert isinstance(r,batches.Result)
    assert r.rounds==len(trace)==est['rounds'] and r.cost==est['cost']
    assert r.current==est['Y'] and r.previous==est['J'] and r.branch==est['branch']
    np.testing.assert_allclose(r.fraction,[est['t1'],est['t2']],rtol=1e-11,atol=1e-14)
    return trace,mask


def run():
    bits,prices,plan=recover()
    records=[]
    for task,name in enumerate(TASKS):
        est=plan['est'][task]
        sub=bits[:,table(task)]
        trace,mask=physical(sub,task,prices,est)
        assert np.array_equal(mask,sub>=0)
        for level,delta in [('marginal',.05),('joint',.05),('study',.05/len(TASKS))]:
            for i in (0,1):
                sides=[i] if level=='marginal' else [0,1]
                ci=audit_ci.bands(N,trace,est['branch'],delta,sides)
                lo,hi=ci[sides.index(i)]
                row=dict(task=task,dataset=name,branch=est['branch'],side=i+1,level=level,
                      estimate=est['t'+str(i+1)],lo=int(lo),hi=int(hi),width=float((hi-lo)/N),
                      lo_y=int(ci[-1,0]),hi_y=int(ci[-1,1]))
                records.append(row)
                if level=='study':print(row)
    f=io.RES/'wili/paid_intervals.csv'
    assert not f.exists()
    io.write('wili/paid_intervals.csv',records)
    print(stamp(BASE/'bands.json',dict(commit=digest(ref(5)),bands=digest(f),
                code=digest(__file__),interval=digest(ROOT/'src/audit_ci.py'),
                inversion=digest(ROOT/'src/quota.py'),plan=digest(ROOT/'notes/83_wili_checks.md'))))


if __name__=='__main__':run()
