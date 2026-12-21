"""X-Tree evaluation sampler stress test. Anonymous option positions only."""
import sqlite3,os,random,json,itertools,hashlib,subprocess
from pathlib import Path
import numpy as np
import identity643 as b
import check643 as independent
OUT=b.ROOT/'results/program/646'
A=b.ROOT/'external/cl-code/sitaocheng--X-Tree'
V=b.ROOT/'external/cl-code/langfengQ--verl-agent'
def pins():
    refs={}
    for base,commit,items in [(A,'068d6409638fe9b40e384cee44e2d8931334fbf7',
                ['webshop/'+q for q in ('README.md','scripts/run_eval.sh','data/build_corpus.py','patches/verl_agent.patch')]),
        (V,'20bd331bdbc9026a5668e11362178e10ab7400c8',['agent_system/environments/env_package/webshop/'+s for s in
             ('envs.py','webshop/web_agent_site/envs/web_agent_text_env.py','webshop/web_agent_site/engine/engine.py','webshop/web_agent_site/engine/goal.py')]
              +['agent_system/environments/env_manager.py','agent_system/multi_turn_rollout/rollout_loop.py','verl/trainer/main_ppo.py',
                 'verl/trainer/ppo/ray_trainer.py','verl/trainer/config/ppo_trainer.yaml'])]:
        for src in items:
            p=base/src
            digest=subprocess.check_output(['git','-C',str(base),'rev-parse',commit+':'+src]).decode().strip()
            blob=p.read_bytes()
            assert hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\x00'+blob).hexdigest()==digest
            refs[str(p.relative_to(b.ROOT))]=b.sha(p)
    for p in (Path(__file__),Path(b.__file__),Path(independent.__file__),b.OUT/'checked.json'):
        refs[str(p.relative_to(b.ROOT))]=b.sha(p)
    assert json.loads((b.OUT/'summary.json').read_bytes())['pins']==b.pins()
    assert b.sha(b.OUT/'summary.json')==json.loads((b.OUT/'checked.json').read_bytes())['report']
    return refs
def run():
    sig=pins();counts=independent.layout();n=sum(counts);product=np.repeat(np.arange(len(counts)),counts)
    rows=[];cumulative=[]
    for base in [123,456,789]:
        seed=base+1000; rng=np.random.RandomState(seed);other=np.random.RandomState(seed)
        lists=[b.order(n,seed+i)for i in range(128)]
        alt=np.stack([independent.mapping(n,k) for k in range(seed,seed+128)])
        assert np.array_equal(np.asarray(lists),alt)
        z=[];pairs=[];ind=[]
        for i in range(4):
            idx=rng.choice(range(500),size=128,replace=False)
            independent_idx=other.permutation(500)[:128]
            assert np.array_equal(independent_idx,idx)
            values=[arr[j]for arr,j in zip(lists,idx.tolist())]
            assert np.array_equal(np.asarray(values),alt[np.arange(128),independent_idx])
            z+=values;pairs+=list(zip(range(128),idx.tolist()));ind+=idx.tolist()
        cumulative+=z
        rows.append(dict(seed=base,slots=len(z),indices=len(set(ind)),worker_index=len(set(pairs)),positions=len(set(z)),
                    products=len(set(product[z].tolist()))))
    assert sig==pins()
    result=dict(rows=rows,combined=dict(slots=len(cumulative),positions=len(set(cumulative)),products=len(set(product[cumulative].tolist()))))
    print(result)
    print('verified',b.put(OUT/'checked.json',dict(report=result,job=os.environ['SLURM_JOB_ID'],source=sig)))
if __name__=='__main__':
    os.umask(0o077);run()
