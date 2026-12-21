"""Independent replay for the live agent. Emits only approved records and audits for the controller."""
from api_stream import (read,sha,fn,ROOT,OUT,VIEWS,Simulator,stage_keys,withheld,incorporate,held_pairs,consultations,analyze,
                         lessons,accepted,parse,order,counts_by_name)
from api_data import write,equal
from api_bank import completed,verify,load_calls
from types import SimpleNamespace
from collections import Counter
import sys,numpy as np
def tag(model,policy,seed=268,version='a0'):return f'api268_{model}_{policy}_{seed}_{version}'
def proof(code):return OUT/(code+'_proof.json')
def replay(code):
    dst=completed(code)
    tasks=read(fn('train','tasks'));pages=read(fn('train','pages'))
    targets=read(fn('train','y'))
    a=SimpleNamespace(**read(dst/'args.json'))
    assert tag(a.model,a.policy,a.seed,a.tag)==code
    names=['api_stream','api_live','api_data','api_student','api_lessons','api_collect','api_prompts','api_bank','api_plan',
            'solver_collect','solver_student','solver_command','lmcore']
    verify(dst,[k+'.py'for k in names])
    statuses=read(dst/'done.json')
    assert statuses['tasks']==sha(fn('train','tasks')) and statuses['pages']==sha(fn('train','pages'))
    assert len(statuses['stats'])==4
    bank={};checks={};history=[];sim=Simulator()
    states=[]
    for t in range(4):
        d=dst/f'stage{t}'
        stat=read(d/'done.json');assert stat==statuses['stats'][t]and stat['t']==t
        keys=stage_keys(tasks,t)
        w,work=load_calls(d/'work')
        assert w==stat['work'] and w['prompts']==len(keys) and {r['uid']for r in work}==set(keys)
        assert {r['policy']for r in work}=={'work'}
        attempts={r['uid']:r['response']for r in work}
        incorporate(sim,tasks,t,attempts,bank,checks)
        valid={k for k in keys if accepted(attempts[k],targets[k])}
        assert len(valid)==stat['passed']
        assert stat['bank']==len(bank)and stat['reserved']==len(checks)
        seen=set(list(tasks)[:(t+1)*691])
        assert (set(checks)|set(bank))<=seen
        assert set(checks).isdisjoint(bank)
        for u in keys:
            assert (u in valid)==(u in bank or u in checks)
            if u in valid:
                r=checks[u]if withheld(u)else bank[u]
                assert equal(r['arg'],targets[u]) and equal(r['arg'],parse(attempts[u]))and r['stage']==t
        rec,tr=lessons(bank,pages,a.policy,history,t,a.steps*a.bs,a.seed)
        assert tr==read(d/'trace.json')and len(tr)==a.bs*a.steps and len(tr)==stat['fit']['rows']
        assert all(k in bank and (not h or h in bank)for k,h,*_ in tr)
        assert np.isfinite(np.load(d/'loss.npy')).all()
        for k,filename in [('loss','loss.npy'),('trace','trace.json'),('exam','exams.json'),('adapter','adapter/adapter_model.safetensors')]:
            assert stat[k]==sha(d/filename)
        plan=held_pairs(checks,t,a.tests,a.seed)
        assert all(u!=v and u in checks and v in checks and checks[u]['name']!=checks[v]['name']for u,v,f in plan)
        info,rows=load_calls(d/'audit');assert info==stat['audit']and info['prompts']==4*len(plan)
        pred={}
        for r in rows:
            p=pred.setdefault(r['policy'],{})
            assert r['uid']not in p
            p[r['uid']]=r['response']
        assert set(pred)=={v+'_'+mode for v in VIEWS for mode in ('page','bare')}
        assert all(set(p)==set(str(i)for i in range(a.tests))for p in pred.values())
        history=analyze(checks,plan,pred)
        assert history==read(d/'exams.json')
        assert {k:sum(e[k]for e in history)for k in pred}==stat['answers']
        current=dict(approved=list(bank),audit=history,passed=len(valid),pilot=len(set(u for u,h,f in plan)),
             accepted=sorted(valid),shown=sum(x[2]for x in tr),combined=sum(bool(x[1])for x in tr),
             train=stat['fit'],log=w,verification=info,adapter=stat['adapter'])
        states.append(current)
        print(code,t,'accepted',len(valid),'examples',len(bank),'docs',current['shown'],'combined',current['combined'],
              'audit',*(stat['answers'][v]for v in ['plain_page','plain_bare','recall_page','recall_bare']),flush=True)
    assert set(tasks)==sim._tried
    write(proof(code),dict(code=code,folder=dst.name,training=sha(fn('train','tasks')),bank=bank,states=states))
def state(code,t):
    assert 0<=t<4
    z=read(proof(code));d=ROOT/'runs'/z['folder'];stat=z['states'][t]
    f=d/f'stage{t}'/'adapter'
    assert z['code']==code and z['training']==sha(fn('train','tasks'))and stat['adapter']==sha(f/'adapter_model.safetensors')
    bank={k:z['bank'][k]for k in stat['approved']}
    assert all(r['stage']<=t for r in bank.values())
    return f,bank,stat['audit']
if __name__=='__main__':
    for arg in sys.argv[1:]:
        k,s=arg.split('-',1)
        replay(tag('olmo'+k,s))
