"""296. A public two-stage actor. Can be driven by either a GPU or a previously committed return stream."""
from collections import Counter
from pathlib import Path
import numpy as np
import time
from budget_prep import bundle,folder,modules,checkpoint,AREACODES,sha,read,write,ROOT,load
from graph_engine import boards,planner,route_path
from graph_public import text
from mask_agent import node_step,wire_step
from fresh_fit import transform
from plan_cert import paths

ARMS=('dense','struct','act','teach')
def stamp(m,a,r,tag):return f'calls296_{m}_{a}_{r}_{tag}'
def source():
    return modules()+[ROOT/'src'/f'{k}.py'for k in ('device_policy','device_eval','fresh_fit','mms_probe','skill_prior')]+[ROOT/'notes/296_deploy_pre.md']
def setup(m,a,r):
    area=AREACODES[a]
    dev=boards(area,'dev')
    info,states=bundle(m,a,r,dev)
    data={u:x for (s,u),x in load(area,['dev']).items()}
    assert list(dev)==list(data)
    return dev,data,info,states
def all_wires(b,zz):
    ns=tuple(i for i,_ in zz)
    p=planner(b,'typed_tree',ns)
    return p.entries if p.first(np.zeros_like(b.ids))is not None else ()
def wire_dense(b,zz,s):
    ns=tuple(i for i,_ in zz)
    path=route_path(b,ns,s)
    return path if path is not None else planner(b,'typed_tree',ns).first(s)

def rollout(dev,cheap,bound,cal,arm,ask):
    assert arm in ARMS
    dense=arm=='dense'
    use={'struct':'logistic','act':'queries','teach':'lessons'}.get(arm)
    def stage_one():
        if dense or arm=='struct':return {u:tuple(b.slots())for u,b in dev.items()}
        return {u:getattr(node_step(b,cheap[u],bound[u]),use)for u,b in dev.items()}
    def stage_two(names):
        if dense:return {u:all_wires(b,names[u])for u,b in dev.items()}
        return {u:getattr(wire_step(b,names[u],cheap[u],bound[u]),use)for u,b in dev.items()}
    times=[];calls=[];views=[]
    s={u:a.copy()for u,a in cheap.items()}
    def collect(requests,idx):
        keys=[(u,j)for u in dev for j in requests[u]]
        value=np.asarray(ask(keys,idx),float)
        assert value.shape==(len(keys),)and np.isfinite(value).all()
        payload=transform(value,cal[idx])
        for (u,j),t in zip(keys,payload):s[u][j]+=bound[u][j]*t
        calls.append(tuple(keys));views.append(value)
    tic=time.perf_counter()
    req=stage_one();t1=time.perf_counter()
    collect(req,0);t2=time.perf_counter()
    zz={u:planner(b,'node').first(s[u])for u,b in dev.items()}
    req=stage_two(zz);t3=time.perf_counter()
    collect(req,1);t4=time.perf_counter()
    links={u:wire_dense(b,zz[u],s[u])for u,b in dev.items()}
    t5=time.perf_counter()
    return (zz,links),calls,views,s,dict(wall=t5-tic,cpu=t1-tic+t3-t2+t5-t4,nodes=t2-t1,edges=t4-t3,
              n0=len(calls[0]),n1=len(calls[1]),queries=sum(map(len,calls)))
def compact(out,dev):
    return [[u,[list(e)for e in out[0][u]],None if out[1][u]is None else [list(e)for e in out[1][u]]]for u in dev]
def unique(aa,bb):
    return sum(x!=y for x,y in zip(aa,bb))
def checks(dev,calls,values,decisions,baseline):
    keys=[v for z in calls for v in z]
    assert len(set(keys))==len(keys)
    seq=np.concatenate(values)
    matched=[i for i,k in enumerate(keys)if k in baseline[1]]
    errors=np.array([abs(seq[i]-baseline[1][keys[i]])for i in matched])
    return dict(flips=unique(compact(decisions,dev),baseline[0]),overlap=len(matched),mismatch=int((errors>0).sum()),
          maxdiff=float(max(errors,default=0.)),unmatched=len(keys)-len(matched))

