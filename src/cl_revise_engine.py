"""Numerical harness for exact finite assignment and cross-visit evidence revision."""
from cl_revise_prior import *
from cl_visit_eval import load_score
from roster_policy import by_cycles,optimum
from revisable_policy import Revisable,normalize
from pathlib import Path
import ctypes,tempfile,subprocess
from contextlib import contextmanager

SOLVER=ROOT/'src/cl_revise.cpp'
METHODS=('joint','local','fixed','fallback','center','frequency')
METRICS='mistakes first flawless current historical changed stable known present drop shifts wildcard chosen frozen final resolution'.split()
@contextmanager
def compile_solver():
    with tempfile.TemporaryDirectory()as tmp:
        path=Path(tmp)/'kernel.so'
        subprocess.run(['g++','-Wall','-O3','-std=c++17','-fPIC','-shared',str(SOLVER),'-o',str(path)],check=True)
        api=ctypes.CDLL(str(path))
        i,f=[np.ctypeslib.ndpointer(dtype=t,flags='C_CONTIGUOUS')for t in (np.int32,np.float64)]
        api.simulate_visits.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_double,i,i,f,i,i,i,i,i,i,i,i,f,f]
        api.assignment_check.argtypes=[f,f]
        api.simulate_visits.restype=api.assignment_check.restype=None
        for j in range(24):
            rng=np.random.default_rng(2170+j)
            w=rng.normal(size=(20,20))*[1,3,100][j%3]
            if j%2:w[:,:j%20]=w[:,:1]
            if not j%4:w=np.floor(w)
            if j==0:w*=0
            out=np.zeros_like(w)
            api.assignment_check(w,out)
            assert np.allclose(out,by_cycles(w),atol=1e-8,rtol=0)
        print('checked all constrained matching scores, 24 randomized panels',flush=True)
        yield api

def packed(value):return np.ascontiguousarray(value,dtype=np.int32)
def base(s,h,pub,limit=None):
    roster=packed(pub['index'])
    sizes=packed([len(g)for g in pub['grid']])
    assert sizes.sum()==24 and sizes.max()==9
    dist=np.zeros((4,9,9),np.int32)
    for t,g in enumerate(pub['grid']):
        for a,b in product(range(len(g)),repeat=2):
            dist[t,a,b]=sum(i!=j for i,j in zip(g[a],g[b]))
    actions=np.zeros((64,9),np.int32)
    for j,t in enumerate(pub['key']):actions[j,:sizes[t]]=enc([pub['local'][j]],sizes[t])[0]
    samples=[(j,r,u,q)for j,q,visits in schedules(s)for r,u in enumerate(visits)]
    if limit:samples=samples[:limit]
    visitors=packed([u for _,_,u,_ in samples]);orders=packed([q for _,_,_,q in samples])
    records=packed([roll('217 released copies',s,j,r).sample(range(B),B)for j,r,_,_ in samples])
    assert np.all(np.sort(records,1)==np.arange(B))and np.all(np.sort(visitors,1)==np.arange(B))
    perm=assignment(s,h)
    past=packed(roster[perm])
    assert np.array_equal(np.sort(perm),np.arange(B))
    return dict(size=sizes,catalog=roster,distance=dist,service=packed(pub['key']),answers=actions,orders=orders,
                visitors=visitors,records=records,old=past)

def sample(s,pub,env,unit):
    n=len(env['orders'])
    actual=np.empty((n,B,4),np.int32)
    for t,g in enumerate(pub['grid']):
        rng=np.random.default_rng(int(fp(['217 modifications',s,t])[:14],16))
        dims=list(map(len,pub['schema'][BASE[t]]['options']))
        before=np.array(np.unravel_index(env['old'][:,t],dims))
        shifted=[]
        for row,d in zip(before,dims):
            delta=rng.integers(1,d,size=(ORDERS*REPEATS,B))[:n]
            change=rng.integers(0,20,size=(ORDERS*REPEATS,B))[:n]<unit
            shifted.append((row+change*delta)%d)
        actual[:,:,t]=np.ravel_multi_index(tuple(shifted),dims)
    if unit==0:assert (actual==env['old']).all()
    return actual

def model(m,s,h,pub,k='shuffle'):
    w,parts,obs,programs=load_score(m,s,h,k,pub)
    work=normalize([parts[t]for t in BASE])
    z=np.zeros((B,4,9),dtype=np.float64)
    for t,v in enumerate(work):z[:,t,:v.shape[1]]=v
    assert np.isfinite(z).all()
    return z,obs
def simulate(api,env,z,present,held,penalty=2.):
    n=len(present)
    assert env['visitors'].shape==(n,B) and env['orders'].shape==(n,64) and present.shape==(n,B,4)
    assert env['old'].shape==(B,4) and env['catalog'].shape==(B,4)and z.shape==(B,4,9)
    assert np.all((present>=0)&(present<env['size']))
    res=np.zeros((n,B,len(METHODS),len(METRICS)))
    ledger=np.zeros((n,3))
    exposed=env['records'].copy()
    exposed[:,:held].sort(axis=1)
    # No identities of withheld records go to the matching algorithm.
    exposed[:,held:]=-1
    api.simulate_visits(n,held,penalty,env['size'],env['catalog'],z,env['distance'],env['service'],
                        env['answers'],env['orders'],env['visitors'],exposed,env['old'],present,res,ledger)
    assert np.isfinite(res).all() and np.isfinite(ledger).all()
    count=res[:,:,:,0]
    assert count.min()>=0 and count.max()<=20 and (count==res[:,:,:,5]+res[:,:,:,6]).all()
    assert np.array_equal(count==0,res[:,:,:,2]==1)
    assert np.allclose(ledger[:,2],res[:,:,0,9].sum(1),atol=1e-6,rtol=0)
    assert np.allclose(ledger[:,0]-ledger[:,1],ledger[:,2],atol=1e-6,rtol=0)
    truth=sum(z[np.arange(B),t,env['old'][:,t]].sum()for t in range(4))
    changes=np.zeros((n,B),np.int32)
    for t in range(4):
        changes+=env['distance'][t,env['old'][:,t],present[:,:,t]]
    gap=ledger[:,0]-truth
    assert (gap>=-1e-6).all()
    bound=gap+penalty*changes.sum(1)
    assert (ledger[:,2]<=bound+1e-5).all()
    if held==B and not changes.any() and penalty>1e4:
        assert np.allclose(ledger[:,2],gap,atol=2e-5,rtol=0)
    if not held:
        assert (count[:,:,0]==count[:,:,1]).all()and(count[:,:,0]==count[:,:,2]).all()
    return res,ledger,gap,changes
def replay(env,pub,obs,present,held,penalty,res,r=0,strategy='joint'):
    roster=[pub['roster'][j]for j in sorted(env['records'][r,:held])]
    system=Revisable({t:pub['schema'][t]for t in BASE},roster,pub['names'],obs,penalty,strategy)
    rows=res[r,:,METHODS.index(strategy)]
    for pos,i in enumerate(env['visitors'][r]):
        start=system.begin(pub['names'][i])
        y=present[r,i]
        plan=np.array(system.proposed)
        assert int((plan==y).sum())==rows[pos,8]
        assert int((plan==env['old'][i]).sum())==rows[pos,7]
        failures=0;last=0;first=0;changed=0
        for j,qid in enumerate(env['orders'][r],1):
            req=pub['queries'][qid];k=req['tool'];t=BASE.index(k)
            actual=call(req,pub['schema'],pub['grid'][t][y[t]])
            msg=system.draft(req)
            expected=execute(req,pub['schema'],compact(actual))
            got=execute(req,pub['schema'],compact(msg))
            assert got is not None and expected is not None
            ok=msg==actual
            if j==1:first=int(ok)
            failures+=int(not ok)
            changed+=int(not ok and y[t]!=env['old'][i,t])
            before=system.feasible[t].sum()
            system.receive(ok)
            if before!=system.feasible[t].sum():last=j
        assert failures==rows[pos,0]and changed==rows[pos,5]and first==rows[pos,1]
        assert abs(start-system.best-rows[pos,9])<1e-6
        assert last==rows[pos,15]and system.finish()
    return len(system.charges)
