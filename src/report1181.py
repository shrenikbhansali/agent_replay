"""Validate program generation and local grading receipts, then jointly resample AppWorld scenarios."""
import sys,os,sqlite3,collections
from pathlib import Path
import numpy as np
from bxproof import ROOT,confirm,tasks,load,sha,freeze
import apptext1181 as t
import live1181 as live
from intervals1168 import Paired
COLUMNS=dict(success=100,full=100,accepted=100,error=100,calls=1)
def analyze(tags,repeat=False):
    runs={};grid={};labels={};prompts={};initial={};starts=None
    for task in tasks(tags,'agent1181'):
        job=task['job'];node=t.OUT/job
        info,rec=confirm(t.OUT,task)
        m,seed,arm=task['args']
        assert rec['model']==m and rec['seed']==int(seed)and info['args']==task['args']
        assert info['pins']==t.pins(m)
        assert info['state']['before']==initial.setdefault(m,info['state']['before'])
        if arm!='base':
            inp=rec['inputs'];assert inp['labels']==labels.setdefault(seed,inp['labels'])
            assert inp['stats']['steps']==84 and inp['stats']['n']==252 and inp['n']==84
            if arm!='mix':assert inp['shown']==(252 if arm=='example'else 0)
        verified=[]
        for name in ('check','replay')if repeat else ('check',):
            receipt=load(node/(name+'.json'))
            assert receipt['source']==rec['check']and receipt['scores']==sha(node/'scores.json')
            assert (receipt['verifier']==rec['verifier'])==(name=='check')
            verified.append(receipt['verifier'])
        assert len(set(verified))==len(verified)
        scores=load(node/'scores.json')
        assert scores['receipt']==info['receipt']and scores['job']==job
        outcomes={};aggregates={}
        for view,values in scores['report'].items():
            rows=values['rows'];assert live.summary(rows)==values['metrics']
            starts_now=[(v['key'],v['scenario'])for v in rows]
            if starts is None:starts=starts_now
            assert starts==starts_now and len(set(starts))==57
            prompt=rec['score'][view]
            assert prompt['n']==57 and prompt['inputs']==prompts.setdefault((m,view),prompt['inputs'])
            assert prompt['items']==prompts.setdefault(m,prompt['items'])
            complete={k:all(v['success']for v in rows if v['scenario']==k)for k in set(y[1]for y in starts)}
            assert sum(complete.values())==values['metrics']['full']
            outcomes[view]=[[x['success'],int(complete[x['scenario']]),x['accepted'],x['error'],x['calls']]for x in rows]
            aggregates[view]=values['metrics']
            assert (m,arm,view)not in grid
            grid[m,arm,view]=np.array(outcomes[view])
            print(m,arm,view,values['metrics'],flush=True)
        runs[job]=dict(rec,marks=aggregates,verified=verified,outcomes=outcomes,grading=sha(node/'scores.json'))
    groups=[x[1]for x in starts]
    ci=Paired(groups,1,1181)
    assert ci.groups==19 and set(collections.Counter(groups).values())=={3}
    contrasts={}
    for m in sorted(initial):
        for a,b in [('independent','example'),('independent','base'),('example','base'),('mix','independent'),('mix','example')]:
            keys=[(m,arm,v)for arm in (a,b)for v in ('none','cue')]
            if not all(k in grid for k in keys):continue
            contrasts['/'.join((m,a,b))]={col:ci.display(*(grid[k][:,j]for k in keys),scale=scale)
                         for j,(col,scale)in enumerate(COLUMNS.items())}
    assert contrasts
    sources={x.name:sha(x)for x in (Path(__file__),t.PLAN,Path(live.__file__),ROOT/'src/intervals1168.py',ROOT/'src/bxproof.py')}
    return dict(sources=sources,columns=list(COLUMNS),units=[sorted(set(groups)).index(k)for k in groups],
                comparisons=contrasts,runs=runs)
if __name__=='__main__':
    name,*tags=sys.argv[1:]
    freeze(t.OUT/(name+'.json'),analyze(tags,repeat=name.endswith('_twice')))
