"""The full response table is confined to this offline paired simulator; only executed logs leave it."""
import numpy as np,json,re,sys,hashlib
from collections import Counter
from solver_data import read,path,hashid,sha,write,OUT
from solver_prompts import ROLES
from solver_chat import readout2
from solver_report import collect,win_price,csvout
from solver_bank import program_path
from lesson_flow import topology,order_flow,flat,expected,probs,margins
from lesson_twin import match,verify,couple_order

def solved(r):
    return r['pred'] is not None and r['pass']
def normalized(role,body,own_answer):
    assert readout2(body,role)==own_answer and own_answer is not None
    msg=body.strip()
    if role in ('calc','ledger'):
        if not re.match(r'(?i)^calc(?:ulator)?\s*:',msg):msg='CALC: '+msg
    elif role=='direct' and len(msg)<28 and not re.search(r'(?i)\bfinal',msg):
        candidate='FINAL: '+msg
        if readout2(candidate,'free')==own_answer:msg=candidate
    assert readout2(msg,'free')==own_answer,(role,msg[:72],own_answer)
    return msg
def learn_entry(ep):
    hits=[r for r in ep['trace']if solved(r)]
    if not hits:return None
    assert len(hits)==1 and solved(ep['trace'][-1])
    r=hits[0]
    t=normalized(r['role'],r['text'],r['pred'])
    return dict(uid=ep['uid'],q=ep['q'],text=t,tool=int(r['role']in ('calc','ledger')),role=r['role'],
                pred=r['pred'],generated=r['generated'],eos=r['eos'])

def fit_teacher(m):
    # Only the separate pilot task set is loaded.
    keys,grid,jobs=collect('pilot',m,'g1')
    truth=read(path('pilot','keys'))
    w=np.array([[grid[k,r]['pred']==truth[k]for r in ROLES]for k in keys])
    n=w.shape[1]
    utility=np.array([int(u in ('calc','ledger'))for u in ROLES])
    c=win_price(w,utility)
    yes,no=match(c,w,'curve')
    up,down=match(c,w,'fixed')
    p=w.mean(0)
    best=np.argsort(-p,kind='stable')
    tool=np.argsort(-p-utility,kind='stable')
    text=np.argsort(-p+utility,kind='stable')
    configs=dict(yes=yes,no=no,mix=(yes+no)/2,up=up,down=down,uniform=flat(n),best=order_flow([best]),
            tool=order_flow([tool]),text=order_flow([text]))
    for keys in [('yes','no','mix'),('up','down','uniform')]:
        for k in keys[1:]:verify(configs[keys[0]],configs[k])
    return configs
def simulation(s,uid,q,truth,grid,program):
    n=len(ROLES)
    # The driver knows the environment for coupling purposes. The policy and the learner do not.
    hit=sum((1<<j) for j,u in enumerate(ROLES)if grid[uid,u]['pred']==truth)
    u=np.random.default_rng(int(hashid(f'length/{s}/{uid}')[:14],16)).random(n+1)
    prefix=couple_order(program,hit,u)
    trail=[]
    before=0
    for j in prefix:
        role=ROLES[j];r=grid[uid,role]
        assert not(before&hit)and (1<<j)&before==0 and program[before,j]>0
        trail.append(dict(role=role,text=r['response'],pred=r['pred'],eos=r['eos'],generated=len(r['ids']),
                   inp=r['inp'],**{'pass':r['pred']==truth}))
        before|=1<<j
    assert bool(hit)==trail[-1]['pass'] and (hit or len(trail)==n)
    return dict(uid=uid,q=q,trace=trail)

def run(m,s=250,split='init'):
    configs=fit_teacher(m)
    programs={k:f.tolist()for k,f in configs.items()}
    target=OUT/f'controller_{m}_{s}.json'
    write(target,dict(roles=list(ROLES),programs=programs))
    keys,grid,jobs=collect(split,m,'g1')
    tasks=read(path(split,'tasks'))
    truth=read(path(split,'keys'))
    csvout(OUT/f'potential_{split}_{m}_g1_jobs.csv',jobs)
    summary=[];allkeys=set();calls={}
    for rule,f in configs.items():
        episodes=[simulation(s,k,tasks[k],truth[k],grid,f)for k in keys]
        bank=[d for ep in episodes if (d:=learn_entry(ep))is not None]
        rounds=[len(ep['trace']) for ep in episodes]
        allkeys.add(tuple(d['uid']for d in bank));calls[rule]=rounds
        tokens=sum(z['generated']for x in episodes for z in x['trace'])
        prompt_tokens=sum(z['inp']for x in episodes for z in x['trace'])
        screen=sum(z['generated']for z in bank)
        ct=Counter(z['role']for z in bank)
        row=dict(source=m,seed=s,split=split,mode=rule,n=len(episodes),solved=len(bank),
             calls=sum(rounds),first=rounds.count(1),tool_pass=sum(z['tool']for z in bank),prompt=prompt_tokens,decoded=tokens,
             accepted=screen,**{f'n_{u}':ct[u]for u in ROLES})
        summary.append(row)
        print(m,s,rule,*[row[k]for k in ('n','solved','calls','first','tool_pass','decoded','accepted')],flush=True)
        log=OUT/f'traces_{split}_{m}_{s}_{rule}.json'
        stamp=write(log,episodes)
        write(program_path(m,rule,s,split),dict(model=m,mode=rule,seed=s,summary=row,bank=bank,episode_sha=stamp,code_sha=sha(target)))
    assert len(allkeys)==1 and calls['yes']==calls['no']==calls['mix'] and calls['up']==calls['down']==calls['uniform']
    csvout(OUT/f'bank_{split}_{m}_{s}.csv',summary)
    print('verified',m,split,s)
if __name__=='__main__':
    for u in sys.argv[1:]:run(u)

