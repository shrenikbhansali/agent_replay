"""Run canonicalized programs in fresh local AppWorld sessions. Export only outcomes and digests."""
import os,json,collections,sys,contextlib
from pathlib import Path
import apps1155 as a
import apps1180 as c
import program1180 as lang
import apptext1181 as t
def grade(candidate,row,docs,view,index):
    from appworld import AppWorld
    assert set(candidate)=={'key','query','code'}
    assert candidate['key']==t.digest(row['tid']) and candidate['query']==t.digest(row['public'])
    out=dict(key=candidate['key'],scenario=t.digest(row['tid'].split('_')[0]),
             raw=t.digest(candidate['code']),accepted=0,calls=0,success=0,error=0,refusal=None)
    try:
        code,calls,_=lang.inspect_source(candidate['code'],set(docs))
    except lang.Refusal as exc:
        return dict(out,refusal=str(exc))
    except (TypeError,AssertionError,ValueError,SyntaxError,RecursionError,OverflowError):
        return dict(out,refusal='parse')
    with AppWorld(task_id=row['tid'],experiment_name=f'program_{view}_{index}',
                  ground_truth_mode='minimal',raise_on_unsafe_syntax=True,
                  null_patch_unsafe_execution=True,max_interactions=1,
                  max_api_calls_per_interaction=1000,timeout_seconds=45)as world:
        assert c.e.public(world.task)==row['public']and c.catalog(world.task)==docs
        requests=world.requester.request_tracker.requests
        before=len(requests)
        with open(os.devnull,'w')as out_log,contextlib.redirect_stdout(out_log),contextlib.redirect_stderr(out_log):
            message=world.execute(code)
            count=len(world.requester.request_tracker.requests)-before
            ok=bool(world.evaluate().success)
        assert 0<=count<=1000
        return dict(out,canonical=t.digest(code),accepted=1,calls=count,success=int(ok),
                    error=int(message.startswith('Execution failed')),referenced=len(calls))
def summary(rows):
    groups=collections.defaultdict(list)
    for x in rows:groups[x['scenario']].append(x['success'])
    assert len(groups)==19 and all(len(v)==3 for v in groups.values())
    return dict(n=len(rows),scenarios=len(groups),full=sum(all(v)for v in groups.values()),
                refusals=dict(collections.Counter(x['refusal']for x in rows if not x['accepted'])),
                **{k:sum(x[k]for x in rows)for k in ('accepted','error','success','calls')})
def run(src,dst):
    lang.test()
    ids=a.setup()['dev']
    _,dev,docs=t.materials()
    assert ids==[x['tid']for x in dev]
    obj=json.loads(Path(src).read_text())
    assert set(obj)=={'none','cue'}
    report={}
    for view in ('none','cue'):
        rows=[]
        for i,(cand,task)in enumerate(zip(obj[view],dev,strict=True)):
            rows.append(grade(cand,task,docs,view,i))
            if i%15==14:print('graded',view,i+1,flush=True)
        report[view]=dict(rows=rows,metrics=summary(rows))
        print(view,report[view]['metrics'],flush=True)
    with Path(dst).open('x')as f:json.dump(dict(inputs=t.digest(obj),report=report),f,sort_keys=True)
if __name__=='__main__':run(*sys.argv[1:])
