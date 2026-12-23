"""Unfiltered BIRD proposals and public-only forecast inputs before any graded student."""
import os,sys,sqlite3
from pathlib import Path
import bird1201 as z
import draft1193 as a
from bird1201 import OUT,ROOT,hx,sha,load,freeze,put
from bxproof import confirm,tasks
from draft1193 import l,adapter_digest
ADVICE=OUT/'advice.json'
MANIFEST=OUT/'drafts.json'
def pins(model):
    return {**z.sources(),**a.pins(model),**{str(p.relative_to(ROOT)):sha(p)for p in
                (Path(__file__),z.INDEX,z.PUBLIC,OUT/'checked.json')}}
def prepare(tk):
    pub=z.inputs();goals=pub['goals']
    ids=l.inputs(tk,[a.prompt(pub['catalog'],x)for x in goals])
    assert len(ids)==len(goals)==294
    assert max(map(len,ids))+a.CAP<=4096
    return goals,ids
def preflight():
    for model in ('o37','qwen3'):
        a.setup(model);tk=l.c.get_tokenizer(model)
        goals,ids=prepare(tk)
        print('drafts',model,len(goals),sum(map(len,ids)),max(map(len,ids)),flush=True)
def proof(node,info,goals,texts,check):
    if not check:
        freeze(node/'complete.json',info)
        return
    job=os.environ['SLURM_JOB_ID']
    assert job!=node.name and info==load(node/'complete.json')
    grades={v:z.grades(goals,ys)for v,ys in texts.items()}
    scores={v:a.assessment(x,goals)for v,x in grades.items()}
    for v,sc in scores.items():print(v,sc,flush=True)
    put(node/'grades.json',grades)
    assert all(sha(node/k)==v for k,v in info['digests'].items())
    freeze(node/'checked.json',dict(info,receipt=sha(node/'complete.json'),verifier=job))
    freeze(node/'scores.json',dict(source=sha(node/'checked.json'),grades=sha(node/'grades.json'),scores=scores))
def run(args,job,check):
    model,seed=args;assert seed=='119301'and model in ('o37','qwen3')
    node=OUT/job
    a.setup(model);lock=pins(model)
    if check:
        prev=load(node/'complete.json')
        assert prev['args']==args and prev['job']==job and prev['pins']==lock
        assert all(sha(node/k)==v for k,v in prev['digests'].items())
        r=None;tk=l.c.get_tokenizer(model);state=prev['state']
    else:
        node.mkdir(parents=True)
        r=l.init(model,int(seed),node);tk=r.tok;state=adapter_digest(r)
    env=load(node/'environment.json')
    assert env['model']==model and env['base']==load(ROOT/'env'/(model+'.json'))and env['seed']==int(seed)
    goals,seqs=prepare(tk);proposals,metrics=a.generate(node,'draft',tk,seqs,r)
    if not check:assert adapter_digest(r)==state
    assert lock==pins(model)
    rec=dict(job=job,args=args,pins=lock,state=state,metrics=dict(draft=metrics),device=env['device'],
             digests={f:sha(node/f)for f in ('environment.json','draft.jsonl.gz')})
    proof(node,rec,goals,dict(draft=proposals),check)
def sources(tags):
    out={};bank={};goals=z.inputs()['goals']
    for t in tasks(tags,'birddraft1201'):
        info,rec=confirm(OUT,t);model=t['args'][0];job=t['job'];node=OUT/job
        assert info['args']==[model,'119301']and info['pins']==pins(model)
        assert model==rec['model']and model not in bank
        scores,diag=a.get_scores(node,goals,info,rec['check'])
        tk=l.c.get_tokenizer(model);size=len(tk);outputs=a.read(node/'draft.jsonl.gz')
        texts=[a.parse(tk,x,size)for x in outputs]
        assert hx(texts)==rec['score']['draft']['output']and len(texts)==len(goals)
        bank[model]={g['id']:x or '[no complete query]'for g,x in zip(goals,texts,strict=True)}
        out[model]=dict(rec,receipt=sha(node/'scores.json'),totals=diag['scores']['draft']['probe'],
                         outcomes=[[int(r[k])for k in ('success','tolerant','valid')]for r in scores['draft']])
    assert set(bank)=={'o37','qwen3'}
    return bank,out
def bank(tags):
    advice,stats=sources(tags);job=os.environ['SLURM_JOB_ID']
    if ADVICE.exists():assert load(ADVICE)==advice
    else:put(ADVICE,advice)
    pub=z.inputs()
    for m in ('o37','qwen3'):
        a.setup(m);tk=l.c.get_tokenizer(m)
        for d in sorted(advice):
            seqs=l.inputs(tk,[a.prompt(pub['catalog'],g,advice[d][g['id']])for g in pub['goals']])
            print('max',m,d,max(map(len,seqs)),flush=True)
            assert max(map(len,seqs))+a.CAP<=4096
        print(m,stats[m]['totals'],flush=True)
    rec=dict(tags=tags,stats=stats,sha=sha(ADVICE),sources={m:pins(m)for m in sorted(advice)})
    if MANIFEST.exists():
        orig=load(MANIFEST);assert orig.pop('job')!=job and orig==rec
        freeze(OUT/'verified.json',dict(rec,receipt=sha(MANIFEST),job=job))
    else:freeze(MANIFEST,dict(rec,job=job))
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='preflight':preflight()
    elif sys.argv[1]=='run':run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
    elif sys.argv[1]=='check':run(sys.argv[3:],sys.argv[2],True)
    elif sys.argv[1]=='bank':bank(sys.argv[2:])
    else:raise ValueError(sys.argv[1])
