"""Assemble the verified training archive and a separate public-only development client."""
from pathlib import Path
import json,gzip,collections,ast,os,hashlib
import apps1155 as a
import apps1177 as e
import program1180 as lang
ROOT=a.root
OUT=ROOT/'results/program/1180'
PLAN=ROOT/'notes/1180_pre.md'
def pins():
    return {str(f.relative_to(ROOT)):a.digest(f)for f in [
        Path(__file__),Path(e.__file__),Path(a.__file__),Path(lang.__file__),PLAN,ROOT/'jobs/apps1180.sh',a.base/'SHA256SUMS']}
def shape(z):
    if isinstance(z,list):return shape(z[0]) if z else []
    if isinstance(z,dict):return list(z)[:24]
    return []
def catalog(t):
    docs=e.docs_of(t)
    for app,apis in t.api_docs.items():
        for name,d in apis.items():
            raw=d.get('response_schemas')or{}
            if isinstance(raw,dict):raw=raw.get('success',{})
            docs[app+'.'+name]['fields']=shape(raw)
    return docs
def execute():
    lang.test();ids=a.setup()
    from appworld import AppWorld
    from appworld.task import Task
    assert len(ids['train'])==90 and len(ids['dev'])==57
    scenario=lambda t:t.split('_')[0]
    assert not set(map(scenario,ids['train']))&set(map(scenario,ids['dev']))
    path=OUT/os.environ['SLURM_JOB_ID'];path.mkdir(parents=True)
    data=[];dev=[];docs=None;reject=collections.Counter();failed=collections.Counter()
    for i,tid in enumerate(ids['train']):
        with AppWorld(task_id=tid,experiment_name='train1180',ground_truth_mode='full',
                      raise_on_unsafe_syntax=True,null_patch_unsafe_execution=True,timeout_seconds=45)as world:
            task=world.task
            public=e.public(task)
            x=catalog(task)
            if docs is None:docs=x
            assert x==docs
            program=task.ground_truth.compiled_solution_code_body
            try:code,calls,_=lang.inspect_source(program,set(docs))
            except lang.Refusal as err:
                reject[str(err)]+=1
                continue
            message=world.execute(code)
            ok=world.evaluate().success
            if ok:
                data.append(dict(tid=tid,scenario=scenario(tid),public=public,code=code,calls=calls))
            else:
                k=message.strip().splitlines()[-1].partition(':')[0]if message.strip()else ''
                failed[k if k.endswith('Error')and k.isidentifier()else'goal']+=1
        if i%15==14:print('train',i+1,len(data),dict(reject),dict(failed),flush=True)
    assert len(data)+sum(reject.values())+sum(failed.values())==90
    for tid in ids['dev']:
        t=Task.load(tid,load_ground_truth=False)
        try:
            assert t.ground_truth is None and catalog(t)==docs
            dev.append(dict(tid=tid,public=e.public(t)))
        finally:t.close()
    assert set(k for x in dev for k in x)=={'tid','public'}
    files={}
    for name,z in [('catalog',docs),('train',data),('dev',dev)]:
        dest=path/(name+'.json.gz')
        with gzip.open(dest,'xt')as f:json.dump(z,f,sort_keys=True,separators=(',',':'))
        files[dest.name]=a.digest(dest)
    sizes=collections.Counter(x['scenario']for x in data)
    rec=dict(sources=pins(),job=path.name,files=files,version=a.md.version('appworld'),
             train=len(data),dev=len(dev),rejected=reject,failed=failed,documented=len(docs),
             scenarios=len(sizes),full=sum(v==3 for v in sizes.values()),
             endpoints=len({j for x in data for j in x['calls']}),dev_scenarios=len(set(map(scenario,ids['dev']))))
    with (path/'checked.json').open('x')as f:json.dump(rec,f,sort_keys=True,indent=2)
    print('archive',rec,flush=True)
if __name__=='__main__':execute()
