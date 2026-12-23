"""Cross-check a result against both Slurm requests and their frozen worker and run digests."""
import json,hashlib,functools
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def load(path):return json.loads(path.read_bytes())
def read(path):
    with path.open('rb')as f:return [json.loads(row)for row in f]
def sha(path):
    h=hashlib.sha256()
    with path.open('rb')as f:
        for block in iter(lambda:f.read(2<<20),b''):h.update(block)
    return h.hexdigest()
@functools.lru_cache(None)
def immutable(path):return sha(path)
def freeze(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x')as f:
        json.dump(data,f,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)
        print(file=f)
    print('saved',path.relative_to(ROOT),sha(path),flush=True)
def tasks(tags,worker):
    for tag in tags:
        rec=ROOT/'logs/checkin1'/tag/'receipts.jsonl'
        rows=read(rec)
        manifest=load(ROOT/'jobs'/(tag+'.json'))
        assert rows[0]['tag']==tag and rows[0]['manifest']==manifest
        assert len(rows)==4*len(manifest)+1
        for f,v in rows[0]['files'].items():assert immutable(ROOT/f)==v,(tag,f)
        for k,(label,gpu,limit,fit,minutes,check)in enumerate(manifest):
            a,b,c,d=rows[k*4+1:k*4+5]
            job,verify=b['accepted'],d['accepted']
            assert a['request'][-len(fit):]==fit and c['request'][-len(check):]==[job if x=='{job}'else x for x in check]
            assert '--dependency=afterok:'+job in c['request'] and job!=verify
            if fit[0]!='src/'+worker+'.py':continue
            assert fit[1]=='run'and check==[fit[0],'check','{job}',*fit[2:]]
            yield dict(tag=tag,label=label,job=job,verifier=verify,gpu=gpu,args=fit[2:],manifest=immutable(ROOT/'jobs'/(tag+'.json')))
def confirm(path,task):
    job=task['job'];node=path/job
    proof=node/'checked.json';info=load(proof)
    assert info['job']==job and info['verifier']==task['verifier']
    assert info['receipt']==sha(node/'complete.json')
    assert {k:v for k,v in info.items()if k not in ('verifier','receipt')}==load(node/'complete.json')
    for k,v in info['digests'].items():assert sha(node/k)==v,(node,k)
    for f,v in info['pins'].items():
        if '/'in f and not f.startswith('/'):assert immutable(ROOT/f)==v,(node,f)
    env=load(node/'environment.json')
    assert task['gpu'].upper()in env['device']
    assert env['base']==load(ROOT/'env'/(env['model']+'.json'))
    return info,dict(task,check=sha(proof),device=env['device'],seed=env['seed'],model=env['model'],
                     inputs=info.get('training'),score=info['metrics'])
