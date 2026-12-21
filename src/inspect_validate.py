"""321. Independent verification from stored predictions and rule parameters. Works with the official scorer runtime."""
from inspect_replay import Engine,Tour,checked,report,OUT,ROOT,read,write,sha,cases,load_run
import numpy as np
from pathlib import Path
from functools import lru_cache
import sys,time,os
def manifest(job):
    stem='issue321_'+job
    p=cases(stem,'policy')
    sig=read(p)
    assert sig['input']==job
    for k,h in sig['issued'].items():assert sha(cases(k,'seal'))==h
    file=OUT/(stem+'_policy.npz')
    assert sha(file)==sig['npz']
    return sig,np.load(file,allow_pickle=False)
def order(s,l):
    visits=[0];mask=np.zeros((2,4),bool)
    rest=[1,2,3]
    while True:
        if l=='four'and rest:
            visits.append(rest.pop(0));continue
        if l=='two' and len(visits)==1:
            mask[0,rest]=True
            visits.append(rest.pop(np.argmax(s[0,rest])))
            continue
        mask[1,visits]=True
        chosen=visits[np.argmax(s[1,visits])]
        if l=='stop'and rest and s[1,chosen]<.70:
            if len(rest)>1:mask[0,rest]=True
            visits.append(rest.pop(np.argmax(s[0,rest])if len(rest)>1 else 0))
        else:break
    return visits,chosen,mask
def crosscheck(job,w):
    sig,z=manifest(job)
    all_names=[]
    scalar=['transfer','latest','arrival','external','stack','neural']
    other=['held','local','omitted','nomemory','heldstack']
    assert len(sig['issued'])==3*len(scalar)+len(other)
    for arm in scalar+other:
        x=z['pred_'+arm]
        assert x.shape==(678,2,4) and np.isfinite(x).all()
        for j in range(2):
            if arm in ['heldstack','stack','external','neural']:continue
            if arm=='omitted':reg=z[f'{j}_transfer_votes'][0]
            else:reg=z[f'{j}_{arm}_votes'].sum(axis=0)
            assert np.allclose(reg+z['pred_neural'][:,j],x[:,j],rtol=1.e-13,atol=1.e-13)
        for depth in (['four','two','stop']if arm in scalar else ['four']):
            k='issue321_'+job+'_'+arm+'_'+depth
            assert k in sig['issued']
            m=z['mask_'+arm+'_'+depth]
            a=load_run(w,k)
            for i,u in enumerate(w.uids):
                ids,choice,obs=order(x[i],depth)
                assert w.trace(u,ids,choice)==a[u]
                assert np.array_equal(m[i],obs)
                heads=[col for col,r in enumerate(m[i,0])if r]
                assert 0 not in heads and obs[1].sum()==len(ids)
            info=read(cases(k,'seal'))['info']
            assert info['decisions']==int(m.sum())and info['detail']==int(m[:,1].sum())
            assert info['model']==(0 if arm=='external'else int(m.sum()))
            all_names.append(k)
    assert set(all_names)==set(sig['issued'])
    z.close()
    return all_names
def run(jobs):
    e=Engine();tic=time.monotonic()
    try:
        dev=Tour('dev')
        names=[]
        for job in jobs:
            if job=='baseline':
                for i in range(4):
                    name='static321_'+str(i);x=load_run(dev,name)
                    for u in dev.uids:assert dev.trace(u,[0,1,2,3],i)==x[u]
                    names.append(name)
            else:names.extend(crosscheck(job,dev))
            print('policy',job,len(names),round(time.monotonic()-tic,2),flush=True)
        all_traces=checked(e,dev,names)
        # All public inputs, decisions and inspect/commit sequences checked before opening any goals.
        e.start_reward()
        report(e,dev,all_traces)
        for job in jobs:
            targets=[n for n in names if n.startswith('static321_' if job=='baseline'else 'issue321_'+job+'_')]
            print('confirmed',job,len(targets),write(cases('check321_'+job,'done'),
               dict(validator=sha(Path(__file__)),grader=sha(ROOT/'src/inspect_replay.py'),job=os.environ['SLURM_JOB_ID'],
                    reports={k:sha(cases(k,'audit'))for k in targets})),flush=True)
    finally:e.close()
if __name__=='__main__':run(sys.argv[1:])
