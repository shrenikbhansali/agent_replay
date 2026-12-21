"""Stress-test numeric split boundaries with anonymous synthetic option positions.
No environment imports, instructions, evaluation rewards or human split files."""
import os,sys,hashlib,math,random,json,collections,itertools,subprocess,csv
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'external/cl-data/skills/webshop'
OUT=ROOT/'results/program/643'
DOC=ROOT/'notes/643_pre.md'
P=DATA/'items_shuffle_1000.json'
A=DATA/'items_ins_v2_1000.json'
REVS={'XMUDeepLIT--G-Skill':'cb31b1c36b1899f5031a0e8b7d7b73b4426b1f6b','TU2021--D2Skill-AgenticRL':'404ae893ef873f24ce7655fed336fcb4a03ff329'}
STEPS=(0,1,5,10,20,40,80,140,200)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x')as o:json.dump(x,o,sort_keys=True,ensure_ascii=False,allow_nan=False)
    return sha(p)
def pins():
    assert sha(A)=='f88a36314a397b53b3d9c3fa5878e5f7b26d35019a51ec83fbedeca61a948f6f'
    assert sha(P)=='30a4765c3a327af72d9a9a95a6b2486d516f0fa1d3ecd83681901ce82a21b269'
    files=[A,P,DOC,Path(__file__),ROOT/'src/shop_source.py']
    for repo,rev in REVS.items():
        code=ROOT/'external/cl-code'/repo
        assert subprocess.check_output(['git','-C',str(code),'rev-parse','HEAD']).decode().strip()==rev
        mod=code/'agent_system/environments/env_package/webshop'
        web=mod/'webshop/web_agent_site'
        a=mod/'envs.py';b=web/'envs/web_agent_text_env.py'
        for p,patterns in [(a,['seed + (i // self.group_n)','self.goal_idxs = range(500)','range(500, len(goals))',
                               'self._rng.choice(self.goal_idxs, size=self.env_num, replace=False)','np.repeat(idx, self.group_n).tolist()']),
                           (b,['random.seed(seed)','random.shuffle(self.goals)','goal = self.goals[idx]'])]:
            for s in patterns:assert s in p.read_text(),(s,p)
        files+=[a,b,web/'engine/goal.py',web/'engine/engine.py']
        if 'G-Skill'in repo:
            files+=[code/q for q in ('recipe/g_skill/scripts/eval_webshop.sh','recipe/g_skill/scripts/run_webshop_common.sh',
                                     'recipe/g_skill/env.py','recipe/GraphGPO/graphgpo_env_manager.py')]
        else:
            files+=[code/q for q in ('examples_d2skill/run_webshop_d2skill.sh','verl/trainer/config/ppo_trainer.yaml','agent_system/environments/env_manager.py')]
    return {str(p.resolve().relative_to(ROOT)):sha(p) for p in files}
def catalog():
    raw=json.loads(P.read_bytes());attr=json.loads(A.read_bytes())
    seen=set();sizes=[]
    for r in raw:
        key=r['asin']
        if key=='nan'or len(key)>10 or key in seen:continue
        seen.add(key)
        if attr[key].get('instruction')is None:continue
        assert attr[key]['instruction_attributes']
        options={name.lower():len(vals)for name,vals in (r['customization_options']or{}).items() if vals is not None}
        sizes.append(math.prod(options.values()))
    return sizes,dict(rows=len(raw),eligible=len(seen),products=len(sizes),nonempty=sum(s>0 for s in sizes),entries=sum(sizes))
def order(n,seed):
    x=list(range(n));random.Random(seed).shuffle(x)
    return x
def perm(seed,sizes,v,controller):
    N=sum(sizes);idx=list(range(N))
    if controller=='workers':
        return [order(N,seed+i)for i in range(16)],[order(N,seed+i+1000)for i in range(v)]
    if controller=='shared':arr=order(N,seed)
    else:
        assert controller=='product'
        blocks=[[]for _ in sizes];count=0
        for index,s in enumerate(sizes):
            blocks[index]=list(range(count,count+s));count+=s
        arr=[q for j in order(len(sizes),seed)for q in blocks[j]]
    assert sorted(arr)==idx
    return [arr]*16,[arr]*v
def inspect(seed,sizes,v,controller):
    n=sum(sizes);sku=[i for i,s in enumerate(sizes)for _ in range(s)]
    train,valid=perm(seed,sizes,v,controller)
    bound=500
    if controller=='product':
        while sku[train[0][bound-1]]==sku[train[0][bound]]:bound+=1
    tr=np.random.RandomState(seed);val=np.random.RandomState(seed+1000)
    idx=val.choice(range(bound),size=v,replace=False)
    targets=[worker[t]for worker,t in zip(valid,idx)]
    assert len(set(idx))==v
    eligible=set().union(*(set(p[bound:])for p in train))
    union=set().union(*(set(p[:bound])for p in valid))
    def count(chosen):
        products={sku[x]for x in chosen}
        return dict(common=sum(k in chosen for k in targets),product=sum(sku[k]in products for k in targets),
            unique_common=len(chosen&set(targets)),different=len(chosen),n_products=len(products))
    avail=count(eligible)
    if controller!='workers':assert not eligible&union
    if controller=='product':assert not avail['product']
    meta=dict(seed=seed,width=v,controller=controller,cut=bound,entries=n,slots=len(targets),
              unique=len(set(targets)),products=len({sku[k]for k in targets}),train_possible=len(eligible),
              validation_possible=len(union),both=len(eligible&union),reachable=avail['common'],product_reachable=avail['product'])
    used=set();out=[]
    for k in range(max(STEPS)+1):
        if k:
            ids=tr.choice(range(bound,n),size=16,replace=False)
            assert not set(idx)&set(ids)
            used.update(p[t]for p,t in zip(train,ids))
        if k in STEPS:out.append(dict(**meta,resets=k,**count(used)))
    return out
def run():
    stamps=pins();sizes,ref=catalog()
    print('catalogue',ref,flush=True)
    rows=[]
    for seed in range(30):
        for v in (64,128):
            for control in ('workers','shared','product'):
                rows.extend(inspect(seed,sizes,v,control))
    print('seed zero',[(r['width'],r['controller'],r['unique'],r['reachable'],r['common'],r['product'])for r in rows if r['seed']==0 and r['resets']==140])
    assert stamps==pins()
    print('done',put(OUT/'summary.json',dict(pins=stamps,meta=ref,revisions=REVS,job=os.environ['SLURM_JOB_ID'],
                  python=sys.version,numpy=np.__version__,cases=put(OUT/'totals.json',rows))))
if __name__=='__main__':
    os.umask(0o077);run()
