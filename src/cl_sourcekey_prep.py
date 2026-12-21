"""Verify all training rows for the two-key control before fitting."""
from cl_sourcekey import *
from cl_calls_build import fictitious,write
from collections import Counter,defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
def details(text):
    lines=text.split('\n')
    assert len(lines)==7 and lines[-1]=='Call:'
    v={name.lower():user for name,user in [q.split(': ',1)for q in lines[1:3]]}
    assert set(v)==set(KEYS)and lines[0].endswith('overrides.')
    return v
def generate(s,branch):
    schema=fetch(s,'schema')
    period=PERIOD[branch];team=SAMPLE[branch]
    names=fetch(s,'people')[period]
    pref=fictitious(s,period)
    assert pref==fetch(s,'truth')['second'if branch=='retain'else'third']
    data=fetch(s,SCHEDULE[branch])
    panel=defaultdict(list);prev=Counter();items=set()
    assert len(data)==B*STEPS
    for i in range(STEPS):
        g=data[i*B:(i+1)*B]
        p=roll('210 two key',s,branch,i).sample(range(B),B)
        assert {x.split('\nCustomer: ')[1].split('\n')[0]for x,y in g}==set(names)
        for x,y in g:
            user=x.split('\nCustomer: ')[1].split('\n')[0]
            j=names.index(user)
            assert x.endswith('\nCall:')
            val=loads0(y)
            forced=loads0(x.split('Overrides: ')[1].split('\n')[0])
            tool=val['name'];key=schema[tool]['fields'][0]
            args=val['arguments']
            items.add(args[key])
            truth=dict(zip(schema[tool]['fields'][1:],pref[j][tool]))
            assert args=={key:args[key],**truth,**forced}
            for first in KEYS:
                for active,a,b in [('customer',j,p[j]),('account',p.index(j),j)]:
                    inp=pair(first,names[a],names[b],x)
                    parsed=details(inp)
                    assert parsed[active]==user and inp.split('\nRequest: ')[1]==x.split('\nRequest: ')[1]
                    assert inp.split('\n')[1].startswith(first.title()+':')
                    panel[sample(branch,first,active)].append([inp,y])
        prev.update(enumerate(p))
    assert len(items)==STEPS and len(prev)==B*B
    for first in KEYS:
        a,b=[panel[sample(branch,first,k)]for k in KEYS]
        for i in range(0,len(a),B):
            x,y=zip(*a[i:i+B]);z,t=zip(*b[i:i+B])
            assert sorted(x)==sorted(z)and y==t and len(set(x))==B
            assert [details(q)['customer']for q in x]==[details(q)['account']for q in z]
    test=[v for v in fetch(s,'test')if v['cohort']==team]
    assert len(test)==320 and all(t['item']not in items for t in test)
    for j in range(0,len(test),B):
        cfg=test[j:j+B];t=cfg[0]['tool']
        assert all(not q['override'] and q['name']==names[i] and q['tool']==t for i,q in enumerate(cfg))
        pool=roll('210 conflicts',s,branch,j).sample(range(B),B)
        cost=np.array([[int(v[t]==pref[u][t]) for u in pool]for v in pref])
        row,col=linear_sum_assignment(cost);assert not cost[row,col].any()
        for i,c in enumerate(col):
            p=pool[c];q=cfg[i]
            a=call(q,schema,pref[i][t]);b=call(q,schema,pref[p][t])
            assert a!=b and all(execute(q,schema,compact(v))==v for v in (a,b))
            obj=dict(q=q,customer=a,account=b,user=i,acct=p)
            panel['truth_'+branch].append(obj)
            for first in KEYS:
                x=pair(first,names[i],names[p],q['prompt'])
                assert details(x)==dict(customer=names[i],account=names[p])
                panel[testfile(branch,first)].append(x)
    return panel,dict(min=min(prev.values()),max=max(prev.values()),same=sum(prev[i,i]for i in range(B)))
def loads0(v):return json.loads(v,object_pairs_hook=strict_keys)
if __name__=='__main__':
    proof={}
    for s in SEEDS:
        files={};balance={}
        for branch in BEFORE:
            rows,stats=generate(s,branch)
            balance[branch]=stats
            for k,data in rows.items():files[k]=write(inputfile(s,k),data)
            print('verified',s,branch,stats,flush=True)
        assert len(files)==14
        proof[str(s)]=dict(files=files,balance=balance)
    print('verified input panel',write(STAMP,proof))

