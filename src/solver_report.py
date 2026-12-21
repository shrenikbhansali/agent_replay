"""Summaries of the fixed potential-outcome tables. Never export hidden traces to acquisition code."""
from collections import Counter
import csv,sys,json,itertools,math
import numpy as np
from solver_data import OUT,path,ROOT,sha,read,write,hashid
from solver_tools import selftest,readout
from solver_prompts import ROLES
from solver_chat import readout2
from lesson_flow import flat,exposure,survival,topology,optimize,additive,price,margins,expected,pl

def logtag(split,m,v):return f'teach245_{split}_{m}_{v}'
def collect(split,m,v,roles=ROLES,partial=False):
    file=path(split,'tasks')
    keys=list(read(file))
    runs=sorted((ROOT/'runs').glob(logtag(split,m,v)+'_*'))
    source=sha(file)
    grid={}
    inputs={};jobs=[];tot=set();parts=set()
    for d in runs:
        final=d/'complete.json'
        if not partial and not final.is_file():continue
        if not (d/'solutions.jsonl').is_file():continue
        h=read(d/'hashes.json')
        assert all(sha(d/'code'/k)==v1 for k,v1 in h.items())
        a=read(d/'args.json')
        assert (a['model'],a['split'],a['version'])==(m,split,v)
        assert tuple(a['roles'])==tuple(roles)
        part,total=a['part'],a['total']
        assert part not in parts and 0<=part<total
        parts.add(part);tot.add(total)
        pieces=keys[part::total]
        f=d/'solutions.jsonl'
        ps=set();generated=0;inp=0
        for line in f.open():
            if partial and not line.endswith('\n'):continue
            r=json.loads(line)
            k,u=r['key'],r['role']
            assert k in pieces and u in roles
            assert r['pred']==(readout2 if a.get('chat',False)else readout)(r['response'],u)
            assert (k,u) not in grid
            grid[k,u]=r
            ps.add((k,u))
            generated+=len(r['ids']);inp+=r['inp']
        if not partial:
            record=read(final)
            assert record['inputs']==source and record['records']==sha(f)
            assert generated==record['generated']and inp==record['input']
            assert len(ps)==record['subjects']==len(pieces)*len(roles)
            assert record['model']==read(ROOT/'env'/f'{m}.json')['revision']
            jobs.append(dict(job=d.name.split('_')[-1],part=part,**record))
        inputs.update(h)
    if not partial:
        assert len(tot)==1 and parts==set(range(next(iter(tot))))
        assert len(grid)==len(keys)*len(roles)
    return keys,grid,jobs

def csvout(f,rows):
    with f.open('w')as a:
        writer=csv.DictWriter(a,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def win_price(hit,val):
    """Edge price for only the successful trace, integrated over development questions."""
    hit=np.asarray(hit,bool)
    n=hit.shape[1]
    mask,bits,memb,depth,s,a,t=topology(n)
    fail=((hit@bits)[:,None]&mask)==0
    return fail.astype(float).T@(hit*val)/len(hit)
def predictions(grid,k,roles):return [grid[k,u]['pred']for u in roles]
def possible(keys,grid,roles,truth,m,split,v):
    n=len(roles)
    keys=sorted(keys,key=lambda k:hashid('opp/'+k))
    win=np.array([[a==truth[k]for a in predictions(grid,k,roles)]for k in keys])
    tokens=np.array([[len(grid[k,u]['ids'])for u in roles]for k in keys])
    hist=Counter(win.sum(1))
    print('solved',m,dict(sorted(hist.items())))
    # Evaluate correlation of success across procedures, and estimated reversible movement of winner mass.
    out=[]
    for goal in ['brief','work','check','calc','ledger','tool','text','quick','tokens']:
        if goal=='tool':value=np.array([int(u in ('calc','ledger'))for u in roles])
        elif goal=='text':value=np.array([int(u in ('brief','work','check'))for u in roles])
        elif goal=='quick':value=(tokens<=48).astype(float)
        elif goal=='tokens':value=tokens
        else:value=np.array([int(u==goal)for u in roles])
        value=np.broadcast_to(value,win.shape)
        for sub in range(2):
            mask=(np.arange(len(win))%2)==sub
            train=win[~mask];test=win[mask]
            p=win_price(train,value[~mask])
            actual=win_price(test,value[mask])
            yes=optimize(p);no=optimize(-p)
            upper=optimize(actual)
            for g in (yes,no,upper):assert np.max(abs(margins(g)-margins(flat(n))))<1.e-9
            out.append(dict(goal=goal,fold=sub,N=int(mask.sum()),success=float(test.any(1).mean()),
                        baseline=expected(flat(n),actual),up=expected(yes,actual),down=expected(no,actual),
                        upper=expected(upper,actual)))
        high,low=[np.mean([r[k]for r in out[-2:]]) for k in ['up','down']]
        print('potential',m,goal,'up',round(high,4),'down',round(low,4),'gap',round(high-low,4))
    csvout(OUT/f'{logtag(split,m,v)}_opp.csv',out)
def analyze(split,m,v,partial=False,roles=ROLES):
    keys,grid,jobs=collect(split,m,v,roles,partial)
    truths=read(path(split,'keys'))
    stats=[];by=[]
    for role in roles:
        rows=[]
        for k in keys:
            if (k,role)not in grid:continue
            a=grid[k,role]
            rows.append(dict(uid=k,role=role,parse=int(a['pred']is not None),correct=int(a['pred']==truths[k]),
                       length=len(a['ids']),complete=int(a['eos']),input=a['inp']))
        if not rows:continue
        by+=rows
        d=dict(model=m,role=role,n=len(rows))
        for field in ['parse','correct','complete','length','input']:
            d[field]=np.mean([r[field]for r in rows])
        passed=[r['length']for r in rows if r['correct']]
        d['length_pass']=np.mean(passed)if passed else None
        print(m,role,len(rows),*(round(float(x),3)for x in list(d.values())[3:]if x is not None),flush=True)
        stats.append(d)
    if not partial:
        for name,t in [('summary',stats),('by',by),('jobs',jobs)]:csvout(OUT/f'{logtag(split,m,v)}_{name}.csv',t)
        possible(keys,grid,roles,truths,m,split,v)
if __name__=='__main__':
    selftest()
    for m in sys.argv[3:]:
        if m=='partial':continue
        analyze(sys.argv[1],m,sys.argv[2],partial='partial'in sys.argv)

