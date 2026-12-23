"""Reproduce complete teacher programs using only the official simulated interface."""
import ast,collections,gzip,json,statistics,hashlib,os,sys
from pathlib import Path
import apps1155 as a
import program1177 as lang
ROOT=a.root
PLAN=ROOT/'notes/1177_pre.md'
OUT=ROOT/'results/program/1177'
def public(t):
    profile={k:getattr(t.supervisor,k) for k in ('first_name','last_name','email','phone_number')}
    return dict(instruction=t.instruction,contact=profile)
def docs_of(t):
    out={}
    for app,docs in t.api_docs.items():
        for name,d in docs.items():
            params=[dict(name=z['name'],required=bool(z['required']),type=str(z.get('type','')))for z in d['parameters']]
            out[app+'.'+name]=dict(description=d.get('description',''),params=params)
    return out
def pins():
    return {str(f.relative_to(ROOT)):a.digest(f)for f in [Path(__file__),Path(a.__file__),Path(lang.__file__),PLAN,ROOT/'jobs/apps1177.sh',a.base/'SHA256SUMS']}
def run():
    os.umask(0o077)
    lang.test()
    ids=a.setup()['train'];assert len(ids)==90
    from appworld import AppWorld
    path=OUT/os.environ['SLURM_JOB_ID'];path.mkdir(parents=True)
    summary=collections.Counter();api=collections.Counter();patterns=collections.Counter();data=[]
    extra=collections.Counter();doc_counts=collections.Counter();failed=collections.Counter()
    source=path/'teachers.json.gz';versions=set();docs={}
    for i,tid in enumerate(ids):
        with AppWorld(task_id=tid,experiment_name='program1177',ground_truth_mode='full',
            raise_on_unsafe_syntax=True,null_patch_unsafe_execution=True,max_interactions=6,
            max_api_calls_per_interaction=150,timeout_seconds=15)as world:
            task=world.task
            record=public(task)
            catalog=docs_of(task)
            token=hashlib.sha256(json.dumps(catalog,sort_keys=True).encode()).hexdigest()
            docs[token]=catalog;doc_counts[len(catalog)]+=1
            source_text=task.ground_truth.compiled_solution_code_body
            syntax=ast.parse(source_text)
            for n in ast.walk(syntax):
                if not isinstance(n,ast.Call):continue
                f=n.func
                if isinstance(f,ast.Attribute):
                    if not ast.unparse(f).startswith('apis.'):extra['method.'+f.attr]+=1
                elif isinstance(f,ast.Name):extra['function.'+f.id]+=1
                else:extra['dynamic']+=1
            try:code,called,methods=lang.inspect_source(source_text,set(catalog))
            except lang.Refusal as e:
                summary['filtered']+=1;failed[str(e)]+=1
                continue
            solution=world.execute(code)
            tracker=world.evaluate()
            if not tracker.success:
                summary['incomplete']+=1
                suffix=solution.splitlines()[-1] if solution.splitlines()else ''
                label=suffix.partition(':')[0]
                failed[label if label.isidentifier()and label.endswith('Error')else 'execution']+=1
                continue
            api.update(set(called));patterns.update(methods)
            data.append(dict(scenario=tid.split('_')[0],tid=tid,record=record,code=code,doc=token,called=called))
            summary['verified']+=1
        if i%15==14:print(i+1,dict(summary),flush=True)
    assert sum(summary.values())==90
    with gzip.open(source,'xt',compresslevel=5)as f:json.dump(dict(data=data,catalogs=docs),f,separators=(',',':'))
    info=dict(job=path.name,version=a.md.version('appworld'),n=len(ids),accepted=summary,reason=failed,
              complete_scenarios=sum(n==3 for n in collections.Counter(x['scenario']for x in data).values()),
              docs=dict(doc_counts),doc_versions=len(docs),unique_apis=len(api),
              lengths=statistics.mean(len(x['code'])for x in data)if data else None,
              constructs=extra,sources=pins(),archive=a.digest(source))
    with (path/'checked.json').open('x')as f:json.dump(info,f,indent=2)
    print(json.dumps(info),flush=True)
if __name__=='__main__':run()
