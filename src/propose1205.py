"""One fixed, unseen instruction model proposes programs on two development corpora."""
import sys,os,sqlite3,tempfile,contextlib
from pathlib import Path
from bxproof import ROOT,load,sha,freeze,tasks,confirm
from trace499 import hx
import draft1193 as a
from draft1193 import l,adapter_digest
import birddraft1201 as p
import unified1158 as gem
OUT=ROOT/'results/program/1205'
PLAN=ROOT/'notes/1205_pre.md'
PAST=ROOT/'results/program/1200/primary.json'
MODELS=('phi14','gr8','ms24','gemma412','o332')
CORPORA=('spider','bird')
def inputs(corpus):
    assert corpus in CORPORA
    pub=a.d.inputs()if corpus=='spider'else p.z.inputs()
    goals=[x for x in pub['goals']if x['pool']=='probe']
    assert len(goals)==len({x['id']for x in goals})==(1063 if corpus=='spider'else 294)
    return pub['catalog'],goals
def pins(m):
    assert m in MODELS
    paths=[Path(__file__),PLAN,PAST,Path(gem.__file__),gem.PKG/'SHA256SUMS']
    return {**p.pins(m),**{str(path.relative_to(ROOT)):sha(path)for path in paths}}
@contextlib.contextmanager
def setup(m):
    assert m in MODELS
    with tempfile.TemporaryDirectory()as tmp:
        if m==gem.MODEL:
            gem.overlay(tmp);gem.configure()
        l.MODELS=tuple(sorted(set(l.MODELS+(m,))))
        yield
def prompt(tk,corpus):
    catalog,goals=inputs(corpus)
    ids=l.inputs(tk,[a.prompt(catalog,g)for g in goals])
    assert len(ids)==len(goals)
    assert max(map(len,ids))+a.CAP<=4096
    return goals,ids
def test(ms):
    for m in ms:
        with setup(m):
            tk=l.c.get_tokenizer(m)
            assert tk.eos_token_id is not None and tk.pad_token_id is not None
            lock=pins(m)
            for corpus in CORPORA:
                goals,ids=prompt(tk,corpus)
                print(m,corpus,len(goals),sum(map(len,ids)),max(map(len,ids)),tk.eos_token_id,flush=True)
            assert pins(m)==lock
def grade(corpus,goals,texts):
    assert not os.environ.get('SLURM_JOB_GPUS')
    result=(a.d.grade if corpus=='spider'else p.z.grades)(goals,texts)
    assert [x['id']for x in result]==[x['id']for x in goals]
    return result
def prove(node,content,decoded):
    assert content==load(node/'complete.json')
    verifier=os.environ['SLURM_JOB_ID']
    assert verifier!=node.name
    summary={};raw={}
    for name,(corpus,goals,texts)in decoded.items():
        raw[name]=grade(corpus,goals,texts)
        summary[name]=a.assessment(raw[name],goals)['probe']
        print('graded',name,summary[name],flush=True)
    assert all(sha(node/f)==v for f,v in content['digests'].items())
    freeze(node/'grades.json',raw)
    receipt=sha(node/'complete.json')
    freeze(node/'scores.json',dict(receipt=receipt,verifier=verifier,grades=sha(node/'grades.json'),scores=summary))
    freeze(node/'checked.json',dict(content,receipt=receipt,verifier=verifier))
def read_scores(node,info):
    score=load(node/'scores.json')
    assert score['receipt']==info['receipt']and score['verifier']==info['verifier']
    assert score['grades']==sha(node/'grades.json')
    raw=load(node/'grades.json')
    assert set(raw)==set(info['metrics'])==set(score['scores'])
    for name,rows in raw.items():
        _,goals=inputs(name.split('_')[0])
        assert [x['id']for x in rows]==[x['id']for x in goals]
        assert a.assessment(rows,goals)['probe']==score['scores'][name]
    return raw,score['scores']
def run(args,job,check):
    m,seed=args;seed=int(seed);assert seed==119301
    node=OUT/job
    with setup(m):
        lock=pins(m)
        if check:
            prev=load(node/'complete.json')
            assert prev['job']==job and prev['args']==args and prev['pins']==lock
            assert all(sha(node/f)==v for f,v in prev['digests'].items())
            tk=l.c.get_tokenizer(m);r=None;state=prev['state']
        else:
            node.mkdir(parents=True)
            r=l.init(m,seed,node);tk=r.tok
            state=adapter_digest(r)
        env=load(node/'environment.json')
        assert env['model']==m and env['base']==load(ROOT/'env'/(m+'.json'))and env['seed']==seed
        items={};metrics={};advice={};files=['environment.json','answers.json']
        for corpus in CORPORA:
            goals,ids=prompt(tk,corpus)
            texts,metrics[corpus]=a.generate(node,corpus,tk,ids,r)
            if not check:assert adapter_digest(r)==state
            items[corpus]=(corpus,goals,texts)
            advice[corpus]=[v or '[no complete query]'for v in texts]
            files.append(corpus+'.jsonl.gz')
        if check:assert load(node/'answers.json')==advice
        else:freeze(node/'answers.json',advice)
        info=dict(job=job,args=args,pins=lock,metrics=metrics,state=state,device=env['device'],
                  digests={f:sha(node/f)for f in files})
        assert pins(m)==lock
        if check:prove(node,info,items)
        else:freeze(node/'complete.json',info)
def collect(tags):
    bank={};proposals={}
    for t in tasks(tags,'propose1205'):
        job=t['job'];node=OUT/job
        info,meta=confirm(OUT,t)
        m=meta['model'];assert m not in proposals and info['args']==t['args']==[m,'119301']
        assert info['pins']==pins(m)
        grades,summary=read_scores(node,info)
        bank[m]=load(node/'answers.json')
        values={k:[[int(x[f])for f in ('success','tolerant','valid','empty')]for x in seq]for k,seq in grades.items()}
        proposals[m]=dict(meta,receipt=sha(node/'scores.json'),grades=summary,outcomes=values)
        print(m,[[k,summary[k]['success'],summary[k]['valid']]for k in CORPORA],flush=True)
    assert set(bank)==set(proposals)==set(MODELS)
    return bank,proposals
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='test':test(sys.argv[2:])
    elif sys.argv[1]=='run':run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
    elif sys.argv[1]=='check':run(sys.argv[3:],sys.argv[2],True)
    else:raise ValueError(sys.argv[1])
