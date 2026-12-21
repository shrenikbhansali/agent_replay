"""Study 260. Tables with identical marginal exposure and different co-observation."""
from collections import Counter,defaultdict
from itertools import product
import json,sys
import numpy as np
from sql_plan import randomstream,read,prep as old_prep,scores,actual,softmax,tie,polar,table_text,message,htxt,docwrite,OUT
from skill_search import load,dumpcsv

ARMS=('forward0','forward1','reverse0','reverse1')
def prep(m):return OUT/f'bundles260_{m}'
def compiler(p,q,perm):
    n=len(p)
    assert n>=5 and len(q)==n and sorted(perm)==list(range(n))
    anchor=perm[np.argmax((q*(1.-p))[perm])]
    rest=perm[perm!=anchor]
    filler=rest[np.argmin((p+q)[rest])]
    middle=rest[rest!=filler]
    order,area=polar(p[middle],q[middle])
    return (int(anchor),int(filler)),middle[order].tolist()
def go(code,first,direction,start,has):
    pair,cycle=code
    m=len(cycle)
    sign=(1-2*first)*direction
    seq=[pair[first]]+[cycle[(start+j*sign)%m]for j in range(m)]+[pair[1-first]]
    assert len(set(seq))==m+2
    trace=[]
    for i in seq:
        trace.append(i)
        if has[i]:return trace
    raise ValueError('no hit')
def coupled(code,length,has):
    # Only the simulator knows which action satisfies the current goal.
    assert sum(has)==1
    pair,cycle=code
    hit=int(np.argmax(has))
    m=len(cycle)
    out={}
    for mode,d in (('forward',1),('reverse',-1)):
        for j in (0,1):
            origin=(cycle.index(hit)-(length-1)*(1-2*j)*d)%m if hit in cycle else length-1
            trace=go(code,j,d,origin,has)
            assert trace[-1]==hit
            out[mode+str(j)]=trace
    for j in '01':assert len(out['forward'+j])==len(out['reverse'+j])
    assert Counter(out['forward0']+out['forward1'])==Counter(out['reverse0']+out['reverse1'])
    return out

def policy_records(m):
    fields,question,cat,requests=map(read,('fields','questions','catalog','requests'))
    z=scores(m);w=scores(m,'questions')
    old=load(old_prep(m)/'manifest.json')
    for src in old:
        db=src['db'];i=src['i'];u=src['u']
        d=fields[db];c=cat[db]
        n=len(d['actions'])
        if n<5:continue
        y=actual(d,c)
        solver=np.where(y.sum(1)==1)[0]
        h=int(randomstream(242,'goal',i).choice(solver))
        assert src['g']==h and len(d['actions'])==n and requests[i][1]==db
        assert requests[i][2]==question[db]['tasks'][u]
        p=softmax(z[db][h]);q=softmax(w[db][u])
        code=compiler(p,q,tie(db,n))
        dist=int(randomstream(260,'rank',i).integers(1,n-1))
        runs=coupled(code,dist,y[h])
        keys={};prompts={}
        for a,log in runs.items():
            docs=[table_text(c['originals'][j],c['columns'][j])for j in sorted(log)]
            string=message(c['originals'],docs,requests[i][2])
            digest=htxt(string)
            keys[a]=digest
            assert prompts.setdefault(digest,string)==string
        # This checks even delimiter counts, not just table membership.
        assert sum(len(prompts[keys['forward'+j]])-len(prompts[keys['reverse'+j]])for j in '01')==0
        yield dict(db=db,i=i,u=u,g=h,anchors=list(code[0]),cycle=code[1],sample=dist,
                   hit=int(np.argmax(y[h])),log=runs,key=keys),prompts

def plan(m):
    rows=[];queries={}
    for x,items in policy_records(m):
        rows.append(x)
        for k,s in items.items():assert queries.setdefault(k,s)==s
    return rows,queries
def generate(m):
    records,prompts=plan(m)
    dst=prep(m);dst.mkdir(exist_ok=True)
    print('inputs',len(records),len(set(x['db']for x in records)),len(prompts),max(map(len,prompts.values())))
    for k,t in [('manifest',records),('prompts',prompts)]:
        print(k,docwrite(dst/(k+'.json'),t))
    print('different examples',sum(any(r['key']['forward'+s]!=r['key']['reverse'+s]for s in '01')for r in records))
if __name__=='__main__':generate(sys.argv[1])
