"""Stage public routing outputs and characterize fields without performance inspection."""
from collections import Counter
from pathlib import Path
import json,os,tarfile,re
from rank2.acquire import sha,ROOT
from rank2.decision import save
from rank2.mt_enroll import norm,hid
LOC=ROOT/'.bench/rank2/routes'
ARCHIVE=LOC/'bench-release.tar.gz'
PIN='b95870f9e60c589e82f7972c91ffa8de9ca89f85'
URL=f'https://huggingface.co/datasets/NPULH/LLMRouterBench/resolve/{PIN}/bench-release.tar.gz'
DIGEST='b79f8cde1a6f029c2efa663a3a3b6f7748defb22341fe59f328cebef6648c8f1'
HOLD=('gpqa','math500','math_500','aime','simpleqa','swe_bench','swebench','hle','arena','tau2')
def decode(b):
    return json.loads(b,parse_int=str,parse_float=str,parse_constant=str)
def quant(x):
    a=sorted(x)
    return [int(a[round(p*(len(a)-1))]) for p in (0,.25,.5,.9,.99,1)]
def screen(raw):
    d=decode(raw)
    if not isinstance(d,dict):return dict(shape=type(d).__name__)
    lists=[k for k,v in d.items() if isinstance(v,list) and v and isinstance(v[0],dict)]
    if len(lists)!=1:return dict(shape='lists',keys=[x for x in d if x.isidentifier() and len(x)<32])
    key=lists[0];assert key.isidentifier() and len(key)<40
    rows=d[key]
    common=set.intersection(*(set(x) for x in rows))
    out=dict(shape=key,n=len(rows),fields=sorted(x for x in common if x.isidentifier()))
    for k in ['origin_query','prompt','prediction','raw_output','score','index','ground_truth']:
        u=[x.get(k) for x in rows]
        a=dict(types=dict(Counter(type(v).__name__ for v in u)))
        if k!='score':
            if k in ('index','origin_query','prompt'):
                ids=[hid(norm(json.dumps(v,sort_keys=True,ensure_ascii=False))) for v in u]
                a.update(distinct=len(set(ids)),ordered=hid(''.join(ids)),bag=hid(''.join(sorted(ids))))
            if all(isinstance(v,str) for v in u):
                a.update(chars=quant(map(len,u)),blank=sum(not v.strip() for v in u))
                if k in ('raw_output','prediction'):
                    a['think_end']=sum('</think>' in v for v in u)
        out[k]=a
    return out

def stage():
    assert ARCHIVE.stat().st_size==1283503080 and sha(ARCHIVE)==DIGEST
    base=Path(os.environ['RANK_PRIVATE'])
    log=dict(job=os.environ['SLURM_JOB_ID'],url=URL,source=DIGEST,program=sha(Path(__file__)),
             inventory={},skip=Counter(),files={})
    with tarfile.open(ARCHIVE,'r|gz') as tar:
        for m in tar:
            if not m.isfile():continue
            parts=m.name.split('/')
            assert parts[0]=='bench-release' and all(x not in ('','..','.') for x in parts)
            suite=parts[1]
            if len(parts)<4 or not m.name.endswith('.json'):
                log['skip']['layout']+=1
                continue
            log['inventory'].setdefault(suite,dict(n=0,bytes=0))
            log['inventory'][suite]['n']+=1;log['inventory'][suite]['bytes']+=m.size
            if suite.lower().startswith(HOLD):
                log['skip'][suite]+=1;continue
            assert m.size<650_000_000
            path=base.joinpath(*parts[1:])
            path.parent.mkdir(parents=True,exist_ok=True)
            b=tar.extractfile(m).read()
            assert len(b)==m.size
            with path.open('xb') as f:f.write(b)
            info=screen(b)
            info['sha']=sha(path);info['model']=parts[-2];info['split']='/'.join(parts[2:-2]);info['suite']=suite
            log['files'][str(path.relative_to(base))]=info
    print('inventory',[(k,x['n']) for k,x in log['inventory'].items()])
    print('shapes',Counter(v['shape'] for v in log['files'].values()))
    assert log['files'] and len(log['inventory'])>10
    save(base/'rbench_stage.json',log)
    print('PASS',len(log['files']),sum(x['n'] for x in log['inventory'].values()))
if __name__=='__main__':stage()
