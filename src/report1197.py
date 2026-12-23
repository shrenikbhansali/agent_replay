"""Verify model-specific receipts without changing the tokenizer process for other families."""
import sqlite3,sys,os
from pathlib import Path
import repro1197 as w
from bxproof import tasks,confirm,load,sha,freeze,ROOT
from trace499 import hx
def full_pins(m):
    z=w.pins(m)
    if m=='qwen3':
        # qwen_panel.configure('fit') appends these fields in the fit and verifier processes.
        z=dict(z,qwen_panel=sha(ROOT/'src/qwen_panel.py'),thinking=False)
    return z
def run(name,tags):
    base={};status={};runs={};fits={};IDs={}
    for t in tasks(tags,'repro1197'):
        job=t['job'];r,rec=confirm(w.OUT,t)
        m,setting,rep=t['args'];node=w.OUT/job
        assert r['args']==t['args']and r['pins']==full_pins(m)
        assert (node/'checked.json').is_file()
        runs[job]=rec
        for env,x in rec['score'].items():
            fit=load(node/env/'fit.json');tokens=load(node/env/'tokens.json')
            assert fit['tokens']==hx(tokens)and len(tokens)==32
            assert dict(fit,bill=hx(fit['bill']))==x
            assert x['deterministic']==(setting!='native')
            assert x['mode']==setting and x['device']==rec['device']
            match=(x['training'],x['probe'],x['budget'],x['before'],x['device'],x['seed'],x['runtime'])
            assert base.setdefault((m,env),match)==match
            key='/'.join((env,m,setting))
            assert rep not in fits.setdefault(key,{})
            fits[key][rep]=(x,tokens,fit['bill'])
            IDs.setdefault(key,{})[rep]=job
    assert fits
    for key,group in sorted(fits.items()):
        if len(group)<2:continue
        counts={k:len(set(x[k]for x,_,_ in group.values()))for k in ('after','bill','tokens')}
        first=group[sorted(group)[0]]
        diffs={}
        for rep,(rec,tok,bill)in sorted(group.items()):
            seq=[i for i,(x,y)in enumerate(zip(first[1],tok,strict=True))if x!=y]
            def changes(field):
                a,b=first[2].get(field),bill.get(field)
                if not isinstance(a,list):return
                assert len(a)==len(b)
                return next((i+1 for i,(q,p)in enumerate(zip(a,b,strict=True))if q!=p),None)
            diffs[rep]=dict(output_rows=seq,first={k:changes(k)for k,x in bill.items()if isinstance(x,list)})
        status[key]=dict(n=len(group),counts=counts,jobs=IDs[key],difference=diffs)
        print(key,counts,[len(q['output_rows'])for q in diffs.values()],flush=True)
    assert status
    paths=[Path(__file__),Path(w.__file__),w.PLAN,ROOT/'src/bxproof.py',ROOT/'src/qwen_panel.py']
    freeze(w.OUT/(name+'.json'),dict(job=os.environ['SLURM_JOB_ID'],sources={p.name:sha(p)for p in paths},
                                    runs=runs,groups=status))
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
