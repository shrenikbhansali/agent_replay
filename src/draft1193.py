"""Frozen drafts for the original Spider schema. No answer field enters the generators."""
import sqlite3,sys,os,gzip,json,time
from pathlib import Path
from trace499 import ROOT,put,hx
from bxproof import sha,load,freeze,confirm,tasks
import sqlbench1193 as d
import cxlearn938 as l
from successor1168 import adapter_digest
OUT=d.OUT
CAP=256
SYS='Write one SQLite SELECT query to answer a question using the supplied database schema. Use the actual table and column names. Return only SQL without Markdown or explanation.'
def pins(model):
    files=[Path(__file__),d.AUDIT,d.PUBLIC,Path(l.__file__),ROOT/'src/cx937.py',ROOT/'src/lmcore.py',
           ROOT/'src/successor1168.py',ROOT/'env'/(model+'.json')]
    if model=='qwen3':files.append(ROOT/'src/qwen_panel.py')
    return {**d.pins(),**{str(f.relative_to(ROOT)):sha(f)for f in files}}
def setup(model):
    assert model in ('o37','qwen3','phi14','gr8')
    if model=='qwen3':
        import qwen_panel
        qwen_panel.configure('fit')
    l.MODELS=tuple(sorted(set(l.MODELS+(model,))))
def prompt(catalog,x,advice=None):
    msg='Database schema\n'+catalog[x['db']]+'\n\nQuestion\n'+x['q']
    if advice is not None:
        msg+='\n\nA draft from another solver, which may be wrong\n'+advice
    return [dict(role='system',content=SYS),dict(role='user',content=msg+'\n\nReturn only the final query.')]
def parse(tk,ids,size):
    assert ids and len(ids)<=CAP and all(isinstance(i,int)and 0<=i<size for i in ids)
    assert tk.eos_token_id not in ids[:-1]
    if ids[-1]!=tk.eos_token_id:
        assert len(ids)==CAP
        return None
    return d.guard.stripped(l.c.decoded(tk,ids[:-1]))
def read(path):
    with gzip.open(path,'rt')as f:return [json.loads(row)for row in f]
def generate(node,name,tk,sequences,r):
    start=time.monotonic();size=len(tk)
    dest=node/(name+'.jsonl.gz')
    assert min(map(len,sequences))>0 and max(map(len,sequences))+CAP<=4096
    if r is None:
        outputs=read(dest)
        assert len(outputs)==len(sequences)
    else:
        outputs=[]
        with gzip.open(dest,'xt',compresslevel=3)as f:
            for i in range(0,len(sequences),256):
                part=l.c.greedy(r,sequences[i:i+256],bs=32,cap=CAP,budget=16384)
                for y in part:print(json.dumps(y,separators=(',',':')),file=f)
                f.flush();outputs.extend(part)
                print(name,len(outputs),sum(map(len,outputs)),round(time.monotonic()-start,1),flush=True)
    texts=[parse(tk,y,size)for y in outputs]
    return texts,dict(inputs=hx(sequences),n=len(texts),output=hx(texts),truncated=sum(a is None for a in texts),
        missing=sum(not a for a in texts),inp=sum(map(len,sequences)),out=sum(map(len,outputs)),
        max_prompt=max(map(len,sequences)),max_output=max(map(len,outputs)))
def assessment(data,goals):
    from collections import Counter
    by={}
    for part in ('fit','probe'):
        rows=[val for x,val in zip(goals,data,strict=True)if x['pool']==part]
        if not rows:continue
        assert all(v['success']<=v['tolerant']<=v['valid']for v in rows)
        by[part]=dict(n=len(rows),status=dict(Counter(v['status']for v in rows)),
                 **{k:sum(v[k]for v in rows)for k in ('valid','same','empty','success','tolerant')},
                 nonempty_solved=sum(v['success']and not v['empty']for v in rows))
    return by
def evaluate(node,items,goals):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES','').strip()or not os.environ.get('SLURM_JOB_GPUS')
    data={};metrics={}
    for view,texts in items.items():
        vals=d.grade(goals,texts)
        metrics[view]=assessment(vals,goals)
        data[view]=vals
        print('graded',view,metrics[view],flush=True)
    put(node/'grades.json',data)
    return metrics
def proof(node,record,goals,items,check):
    if check:
        prev=load(node/'complete.json');assert record==prev and os.environ['SLURM_JOB_ID']!=record['job']
        scores=evaluate(node,items,goals)
        assert all(sha(node/f)==h for f,h in record['digests'].items())
        freeze(node/'checked.json',dict(record,receipt=sha(node/'complete.json'),verifier=os.environ['SLURM_JOB_ID']))
        freeze(node/'scores.json',dict(source=sha(node/'checked.json'),grades=sha(node/'grades.json'),scores=scores))
    else:freeze(node/'complete.json',record)
def get_scores(node,goals,info,checked):
    report=load(node/'scores.json')
    assert report['source']==checked and report['grades']==sha(node/'grades.json')
    rows=load(node/'grades.json')
    assert set(rows)==set(info['metrics'])
    for k,x in rows.items():
        assert [r['id']for r in x]==[g['id']for g in goals]and len(x)==info['metrics'][k]['n']
        assert assessment(x,goals)==report['scores'][k]
    return rows,report
def prepare(tk):
    public=d.inputs()
    seqs=l.inputs(tk,[prompt(public['catalog'],x)for x in public['goals']])
    assert max(map(len,seqs))+CAP<=4096
    print(len(seqs),min(map(len,seqs)),max(map(len,seqs)),sum(map(len,seqs)),flush=True)
    return public['goals'],seqs
def run(args,job,check):
    model,seed=args
    assert seed=='119301'
    node=OUT/job
    setup(model);lock=pins(model)
    if check:
        prev=load(node/'complete.json')
        assert prev['args']==args and prev['pins']==lock and prev['job']==job
        assert all(sha(node/f)==v for f,v in prev['digests'].items())
        r=None;tk=l.c.get_tokenizer(model);state=prev['state']
    else:
        node.mkdir(parents=True)
        r=l.init(model,int(seed),node)
        tk=r.tok;state=adapter_digest(r)
    env=load(node/'environment.json')
    assert env['model']==model and env['base']==load(ROOT/'env'/(model+'.json'))and env['seed']==int(seed)
    goals,seqs=prepare(tk)
    proposals,metrics=generate(node,'draft',tk,seqs,r)
    if not check:assert adapter_digest(r)==state
    assert lock==pins(model)
    rec=dict(job=job,args=args,pins=lock,state=state,metrics=dict(draft=metrics),device=env['device'],
             digests={f:sha(node/f)for f in ('environment.json','draft.jsonl.gz')})
    proof(node,rec,goals,dict(draft=proposals),check)
if __name__=='__main__':
    os.umask(0o077)
    op=sys.argv[1]
    if op=='preflight':
        model=sys.argv[2];setup(model);prepare(l.c.get_tokenizer(model))
    elif op=='run':run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
    elif op=='check':run(sys.argv[3:],sys.argv[2],True)
    else:raise ValueError(op)
