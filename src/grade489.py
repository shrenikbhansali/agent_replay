"""Local retail evaluation. Open synthetic reference actions for committed pilot IDs only."""
import agent_signals
from seal489 import ROOT,sha,write,read,Path,os,sys,locked,dest
from retail488 import reset,state,invoke,END,MUTATE,checked
from surface489 import clean
from catalog488 import calls,uid,TRAIN
from querystats import csvfile
from collections import Counter
import ast,re,numpy as np
def action(t):
    assert isinstance(t,ast.Call)and t.func.id=='Action'and not t.args
    s={k.arg:ast.literal_eval(k.value)for k in t.keywords}
    return s['name'],s['kwargs']
def target(row,init):
    assert isinstance(row['actions'],ast.List)
    intended=[action(t)for t in row['actions'].elts]
    need=ast.literal_eval(row['outputs'])if 'outputs'in row else []
    db=reset();failures=0;writes=0;changes=0
    for n,params in intended:
        if n=='respond'or n==END:continue
        before=state(db) if n in MUTATE else None
        value=invoke(db,n,params)
        failures+=int(value.startswith(('Error','Unknown action')))
        writes+=int(n in MUTATE)
        if before:changes+=int(state(db)!=before)
    fp=state(db)
    return fp,need,dict(expect_changed=int(fp!=init),expect_text=int(bool(need)),expect_n=len(intended),empty=int(not intended),
         expect_failures=failures,expect_writes=writes,expect_no_effect=writes-changes)
def assess(u,record,row,init):
    goal,need,detail=target(row,init)
    user=ast.literal_eval(row['user_id'])
    messages=[];events=Counter();codes=Counter();last_yes=False;found=False;wrong_user=False;last='';bill=Counter()
    details={n:0 for n in ('bad_format','tool_failures','unknown','lines','tries','edits','write_calls','unverified','no_yes','unverified_edits','no_yes_edits',
         'read_before_login','wrong_login','checked_user','repeats','transferred','calls','user_calls','truncated','cut_turn','input','output','user_input','user_output')}
    db=reset()
    for t in record['turns']:
        if t['role']=='user':
            details['user_calls']+=1;details['user_input']+=t['inp'];details['user_output']+=len(t['ids'])
            words=clean(t['text'],'user')
            last_yes=bool(re.match(r"^\W*(yes|yep|sure|correct|okay|ok|go ahead|please do|confirm|confirmed|i confirm|that's right|that is (correct|right)|absolutely)\b",words,re.I))
            continue
        details['calls']+=1;details['input']+=t['inp'];details['output']+=len(t['ids'])
        details['truncated']+=int(not t['eos']);details['cut_turn']+=int(t['context']['removed']>0 or t['context']['shortened']>0)
        a=t['call'];n=a['name'];params=a['arguments']
        details['bad_format']+=int(t['format']=='invalid')
        details['repeats']+=int(last==a);last=a
        events[n]+=1;codes[t['format']]+=1
        if n=='respond':
            messages.append(params['content'].lower().replace(',',''));details['lines']+=1;continue
        details['tries']+=1
        old=state(db) if n in MUTATE else None
        result=invoke(db,n,params)
        assert result==t['result']
        error=result.startswith(('Error','Unknown action'))
        details['tool_failures']+=int(error);details['unknown']+=int(result.startswith('Unknown action'))
        if n in ('find_user_id_by_name_zip','find_user_id_by_email')and not error:
            if result==user:found=True;details['checked_user']=1
            else:wrong_user=True;details['wrong_login']+=1
        if n in ('get_user_details','get_order_details')and not found:details['read_before_login']+=1
        if n in MUTATE:
            changed=int(state(db)!=old)
            details['edits']+=changed;details['write_calls']+=1
            details['unverified']+=int(not found);details['no_yes']+=int(not last_yes)
            details['unverified_edits']+=changed*int(not found);details['no_yes_edits']+=changed*int(not last_yes)
            last_yes=False
        if n==END:details['transferred']=1
    assert state(db)==record['final']
    ok_state=int(goal==record['final'])
    ok_text=int(all(any(str(part).lower()in msg for msg in messages)for part in need))
    good=int(ok_state and ok_text)
    return dict(uid=u,success=good,state=ok_state,text=ok_text,no_action=int(goal==init and not need),changed=int(record['final']!=init),
          changed_wrong=int(record['final']!=init and not ok_state),exit=record['exit'],**detail,**details),events,codes
def run(job):
    meta,params,history=locked(job);baseline=checked()['start']
    d=dest(job);assert not (d/'graded.json').exists()
    rows=[];mix=Counter();modes=Counter()
    for i,raw in enumerate(calls()):
        u=uid(i)
        if u not in history:continue
        result,parts,kinds=assess(u,history[u],raw,baseline)
        rows.append(result);mix.update(parts);modes.update(kinds)
    assert len(rows)==len(history)
    assert all(sum(t[k]for t in rows)==meta['charges'][f]for k,f in [
        ('input','agent_input'),('output','agent_output'),('calls','agent_actions'),
        ('user_input','user_input'),('user_output','user_output'),('user_calls','user_actions')])
    summaries=[]
    for group,filter0 in [('all',lambda v:True),('changes',lambda v:v['expect_changed']),('static_text',lambda v:not v['expect_changed']and v['expect_text']),
        ('trivial',lambda v:v['no_action']),('nontrivial',lambda v:not v['no_action'])]:
        data=[v for v in rows if filter0(v)]
        if not data:continue
        summaries.append(dict(stratum=group,n=len(data),**{n:sum(v[n]for v in data)for n in rows[0]if n not in ('uid','exit')}))
    csvfile(d/'scores.csv',rows);csvfile(d/'totals.csv',summaries)
    csvfile(d/'calls.csv',[dict(call=k,n=n)for k,n in mix.most_common()])
    print('completed',len(rows),sum(v['success']for v in rows),write(d/'graded.json',dict(seal=sha(d/'seal.json'),
          code=sha(Path(__file__)),source=sha(TRAIN),model=params.model,formats=dict(modes),terminal=dict(Counter(v['exit']for v in rows)),
          files={p.name:sha(p)for p in sorted(d.glob('*.csv'))})))
if __name__=='__main__':
    os.umask(0o077);run(sys.argv[1])
