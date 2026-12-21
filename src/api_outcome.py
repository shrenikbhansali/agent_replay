"""Independent grading. Check data, hashes, ordered training examples and every call outcome."""
from api_data import OUT,read,write,sha,fn,accepted,dump
from api_lessons import loadlog,hashes,curriculum,evaluation
from api_plan import GUIDES,planfile
from api_bank import completed,verify,load_calls
from types import SimpleNamespace
from collections import Counter,defaultdict
import json,sys,numpy as np
CODES=('api_student','api_lessons','api_collect','api_data','api_bank','api_plan','api_prompts',
       'solver_student','solver_command','solver_collect','lmcore')
def spec(model,method,view,split='dev',seed=266,tag=None,source=None):
    if source is None:source=model
    if tag is None:tag='v0'if view=='plain'else'r0'
    return f'api266_{split}_{model}_{source}_{method}_{seed}_{tag}'
def path(code):return OUT/(code+'.json')
def grade(code):
    d=completed(code)
    a=SimpleNamespace(**read(d/'args.json'))
    m=a.source or a.model
    assert spec(a.model,a.method,a.views[0],a.split,a.seed,a.tag,m)==code
    st,rows=load_calls(d)
    verify(d,[k+'.py' for k in CODES])
    assert st['inputs']==hashes(m,a.split)
    ex,pages=loadlog(m)
    if a.method!='base':
        epi,trace=curriculum(ex,pages,a.method,a.steps*a.bs,a.seed)
        assert trace==read(d/'curriculum.json')
        assert st['training']['adapter']==sha(d/'adapter'/'adapter_model.safetensors')
        assert np.isfinite(np.load(d/'loss.npy')).all()
        assert all(s==dump(ex[r[0]]['arg'])for (q,s),r in zip(epi,trace))
    exp=set((uid,p)for p,qs in evaluation(a,ex)for uid,q in qs)
    assert len(exp)==len(rows)and exp==set((r['uid'],r['policy'])for r in rows)
    data=read(fn(a.split,'tasks'));y=read(fn(a.split,'y'));assert list(data)==list(y)
    correct=Counter();stats=Counter();v=defaultdict(lambda:defaultdict(dict))
    for r in rows:
        uid,j=r['uid'].split('-')
        assert len(r['ids'])<=a.limit and (r['eos']or len(r['ids'])==a.limit)
        name=data[uid]['tools'][int(j)]
        truth={t['name']:t['arguments']for t in y[uid]['answer']}
        ok=name in truth and accepted(r['response'],truth[name])
        if ok:correct[r['policy']]+=1
        stats[r['policy']]+=int(name in truth)
        v[uid][r['policy']][j]=[int(ok),r['inp'],len(r['ids']),int(r['eos'])]
    summary=dict(d=d.name,a=vars(a),stats=st,correct=correct,withname=stats,v={u:v[u]for u in data})
    write(path(code),summary)
    print(d.name,len(rows),correct,stats,st['output'],round(st['wall'],1),flush=True)
    return summary
def get(code):
    return read(path(code))if path(code).exists()else grade(code)
def main():
    for specifier in sys.argv[1:]:
        if specifier.startswith('api266_'):grade(specifier);continue
        for item in specifier.split(','):
            model,method,view=item.split('-')
            grade(spec('olmo'+model,method,view))
if __name__=='__main__':main()
