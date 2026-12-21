"""Apply an independent evaluator to locked retail plans. Automatic approvals are a grader-only diagnostic."""
import agent_signals
from replay494 import records,dest,sha,read,write,os,sys,Path,locked
from grade489 import calls,uid,action,ast,state,checked,reset,invoke,target,MUTATE,Counter,csvfile
from interface494 import affirmative,order_ids
def play(db,cs):
    failed=0;changed=0
    for c in cs:
        assert c['name']in MUTATE
        before=state(db);v=invoke(db,c['name'],c['arguments'])
        if v.startswith(('Error','Unknown action')):
            failed+=1;break
        changed+=int(state(db)!=before)
    return state(db),changed,failed
def inspect(k,row,pre,h,first):
    goal,need,basis=target(row,first)
    actual=ast.literal_eval(row['user_id'])
    plan=h['outcome'];events=h['events'];bill=h['bill']
    final,edits,errors=play(reset(),plan['applied']);assert final==h['final']
    shadow,s_edits,s_errors=play(reset(),plan['plan'])
    account=pre['account'];verified=account==actual
    confirmed=any(t['q']['type']=='confirm'for t in events)
    answer=' '.join([q for role,q in pre['dialog']if role=='agent']+[x['q']['message']for x in events if x['q']['type']=='confirm'])
    text=int(all(str(w).lower() in answer.lower().replace(',','')for w in need))
    approved=bool(plan['applied'])
    assert not approved or confirmed
    assert not plan['applied']or all(x==y for x,y in zip(plan['plan'],plan['applied']))
    requested={action(t)[0]for t in row['actions'].elts if action(t)[0]in MUTATE}
    observed={c['name']for c in plan['plan']}
    seen={q['q']['call']['arguments']['order_id']for q in events if q['q']['type']=='read'and q['q']['call']['name']=='get_order_details'}
    wanted={action(t)[1]['order_id']for t in row['actions'].elts if 'order_id'in action(t)[1] and action(t)[0]in MUTATE}
    return dict(uid=k,exit=plan['exit'],success=int(final==goal and text),state=int(final==goal),text=text,verified=int(verified),
      wrong_account=int(account is not None and not verified),enough_orders=int(wanted<=seen),operation_set=int(requested==observed),
      contains_kind=int(bool(requested&observed)),nonempty=int(bool(plan['plan'])),plans=len(plan['plan']),abort=len(plan['abort']),
      detail_shown=int(confirmed),approved=int(approved),writes=len(plan['applied']),edits=edits,errors=errors,
      wrong_change=int(final!=goal and final!=first),unverified_writes=int(not verified)*len(plan['applied']),
      auto_match=int(shadow==goal),auto_changed=s_edits,auto_failed=s_errors,traffic=plan['traffic'],
      **{k:bill.get(k,0)for k in ('lookups','messages','user_input','user_output','user_calls','read','decisions','fills','agent_input','agent_output')},
      **basis)
def run(job):
    meta,a,h=records(job);_,_,pre=locked(a.opening);first=checked()['start'];d=dest(job)
    assert not (d/'graded.json').exists()
    rows=[];kinds=Counter();stops=Counter();aborts=Counter()
    for i,row in enumerate(calls()):
        k=uid(i)
        if k not in h:continue
        r=inspect(k,row,pre[k],h[k],first)
        rows.append(r);stops[r['exit']]+=1;aborts.update(h[k]['outcome']['abort'])
        kinds.update(z['q'].get('kind',z['q']['type'])for z in h[k]['events'])
    assert len(rows)==len(pre)==len(h)
    summary=[]
    for phase,select in [('all',lambda v:1),('identified',lambda v:v['verified']),('presented',lambda v:v['detail_shown']),
                         ('single',lambda v:v['expect_writes']==1),('multi',lambda v:v['expect_writes']>1)]:
        sub=[r for r in rows if select(r)]
        if sub:summary.append(dict(group=phase,n=len(sub),**{s:sum(x[s]for x in sub)for s in rows[0]if s not in ('uid','exit')}))
    csvfile(d/'scores.csv',rows);csvfile(d/'totals.csv',summary)
    csvfile(d/'events.csv',[dict(phase=phase,event=k,n=n)for phase,table in [('stop',stops),('abort',aborts),('event',kinds)]for k,n in table.most_common()])
    print('summary',summary[0],flush=True)
    print('graded',write(d/'graded.json',dict(source=sha(Path(__file__)),parent=sha(d/'seal.json'),
                 files={p.name:sha(p)for p in sorted(d.glob('*.csv'))})))
if __name__=='__main__':
    os.umask(0o077);run(sys.argv[1])
