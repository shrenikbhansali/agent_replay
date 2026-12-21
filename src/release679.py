"""Verify two benchmark implementations from syntax trees. Never import external code."""
import ast,os
from trace499 import ROOT,Path,hx,sha,put
BASE=ROOT/'external/cl-code'
MEM=BASE/'ericjiang18--MemCon'
ER=BASE/'Bilgecelik--CaLLM-code'
SRC=MEM/'hmf/alfworld_runners'
OUT=ROOT/'results/program/679'
def get(nodes,kind,name):
    [f]=[x for x in nodes.body if isinstance(x,kind)and x.name==name]
    return f
def fn(t,name):return get(t,ast.FunctionDef,name)
def cls(t,name):return get(t,ast.ClassDef,name)
def value(t,name):
    [v]=[x.value for x in t.body if isinstance(x,ast.Assign)and ast.unparse(x.targets[0])==name]
    return ast.literal_eval(v)
def calls(t,name):
    return sorted([x for x in ast.walk(t)if isinstance(x,ast.Call)and ast.unparse(x.func)==name],key=lambda x:x.lineno)
def main():
    pins={}
    def pin(p):
        pins[str(p.relative_to(ROOT))]=sha(p)
        return p
    def tree(p):return ast.parse(pin(p).read_text())
    pin(Path(__file__).resolve())
    assert pin(MEM/'.git/refs/heads/main').read_text().strip()=='aa15afc9406aab8854b957ebfea08816997de882'
    assert pin(ER/'.git/refs/heads/main').read_text().strip()=='a5275c001c82b53056b2b408f34cfa951f20dc08'
    main=tree(SRC/'run_full_experiment.py')
    route=fn(main,'run_interactive')
    opts=value(main,'INTERACTIVE_BENCHMARKS')
    assert opts==['alfworld','sciworld','pddl']and len(calls(main,'run_interactive'))==1
    [entry]=calls(route,'runner.run_alfworld')
    assert not entry.args and {k.arg for k in entry.keywords}=={'max_tasks','output_path','memory_backend'}
    limit=next(k.value for k in entry.keywords if k.arg=='max_tasks')
    assert isinstance(limit,ast.IfExp)and ast.unparse(limit.test)=="benchmark == 'alfworld'"
    base=tree(SRC/'base.py')
    body=fn(cls(base,'ALFWorldRunner'),'run_alfworld')
    targets={}
    for f in ('get_env','get_task','get_dataset_system_prompt'):
        [c]=calls(body,f)
        targets[f]=ast.literal_eval(c.args[0])
        assert targets[f]=='alfworld'
    runners=[]
    for name in value(main,'FRAMEWORKS'):
        p=SRC/(name+'_runner.py')
        mod=tree(p)
        [obj]=[x for x in mod.body if isinstance(x,ast.ClassDef)and any(ast.unparse(v)=='ALFWorldRunner'for v in x.bases)]
        assert not any(getattr(v,'name',None)=='run_alfworld'for v in obj.body)
        assert len(calls(fn(main,'get_runner'),obj.name))==1
        runners.append(dict(framework=name,implementation=obj.name))
    cfg=pin(MEM/'tasks/env_configs/alfworld_config.yaml').read_text()
    assert 'split: eval_out_of_distribution'in cfg
    observed=[dict(request=t,limit=ast.literal_eval(limit.body if t=='alfworld'else limit.orelse),**targets)for t in opts]
    pin(MEM/'scripts/run_full_experiment.sh')
    er=tree(ER/'baselines/er.py')
    cost=fn(cls(er,'ERTrainer'),'compute_loss')
    [par]=calls(cost,'concat_inputs')
    [draw]=calls(cost,'self.buffer.get_data')
    a,b=calls(cost,'self.buffer.add_data')
    assert a.lineno<draw.lineno<par.lineno<b.lineno
    assert [ast.unparse(k)for k in b.args]==[ast.unparse(k)for k in par.args[:3]]
    [assign]=[k for k in ast.walk(cost)if isinstance(k,ast.Assign)and k.value==par]
    assert [ast.unparse(k)for k in assign.targets[0].elts]==[ast.unparse(k)for k in b.args]
    assert len(calls(fn(cls(er,'Buffer'),'add_data'),'reservoir'))==1
    info=dict(replay_draw=draw.lineno,concat=par.lineno,later_insert=b.lineno)
    obj=dict(job=os.environ['SLURM_JOB_ID'],pins=pins,runners=runners,dispatch=observed,max_steps=value(base,'MAX_STEPS'),er=info)
    print(observed,runners,info)
    print('verified',put(OUT/'checked.json',obj))
if __name__=='__main__':
    os.umask(0o077);main()
