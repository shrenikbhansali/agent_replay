"""A paired workload of autonomous field lookups and fresh SQL requests."""
from schema_stream import randomstream
from schema_pair import read,OUT,scores,actual,softmax,polar,tie,htxt,sha
from lesson_cycle import traverse
from schema_load import docwrite
import json,sys
from collections import defaultdict
import numpy as np

ARMS=('cycle','reverse','uniform','greedy','pending','one','trade','full')
def prep(m):return OUT/f'sql242_{m}'
def apply_rank(z,perm):return perm[np.argsort(-z[perm],kind='stable')]
def propose(p,q,draw,perm):
    greedy=apply_rank(p,perm)
    pending=apply_rank(q,perm)
    one=np.r_[pending[0],greedy[greedy!=pending[0]]]
    trade=apply_rank((q-.25)/np.maximum(p,1e-12),perm)
    order,area=polar(p[perm],q[perm])
    cycle=perm[order]
    if area<=1e-12 and draw.integers(2):cycle=cycle[::-1]
    return dict(uniform=draw.permutation(len(p)),cycle=cycle,reverse=cycle[::-1],greedy=greedy,pending=pending,one=one,trade=trade)
def run_tools(parts,fields,goal):
    def visit(order):
        log=[]
        for j in order:
            log.append(int(j))
            if goal in fields[j]:return log
        raise ValueError('unsolvable')
    result={'uniform':visit(parts['uniform'])}
    pos=len(result['uniform'])
    hit=result['uniform'][-1]
    for arm,order in parts.items():
        if arm=='uniform':continue
        if arm in ('cycle','reverse'):
            # Couple the simulator's uniforms across worlds using the reference run only.
            start=int(np.where(order==hit)[0][0])-pos+1
            order=traverse(order,start,1)
        result[arm]=visit(order)
        assert result[arm][-1]==hit
        if arm in ('cycle','reverse'):assert len(result[arm])==pos
    result['full']=list(range(len(fields)))
    return result
def table_text(name,cols):
    return name+' ('+', '.join(k for k,t in cols)+')'
def message(all_names,described,q):
    return ('Write a single SQLite SELECT statement that answers the question. Respond only with the query, '
           'without explanation or Markdown. Use the table names as given. The available descriptions may be incomplete.\n'
           'Tables: '+', '.join(all_names)+'\nKnown columns:\n'+'\n'.join(described)+'\nQuestion: '+q)
def prepare(m):
    field,question,cat,requests=map(read,('fields','questions','catalog','requests'))
    z=scores(m);w=scores(m,'questions')
    qmap=defaultdict(list)
    for i,d,q in requests:qmap[d].append((i,q))
    records=[];distinct={};counts=defaultdict(list)
    for db,x in field.items():
        menu=cat[db]
        n=len(x['actions'])
        if n<3:continue
        solver=np.where(actual(x,menu).sum(1)==1)[0]
        if not len(solver):continue
        perm=tie(db,n)
        for u,(i,question_text)in enumerate(qmap[db]):
            assert question_text==question[db]['tasks'][u]
            g=int(randomstream(242,'goal',i).choice(solver))
            goal=x['tasks'][g]
            p=softmax(z[db][g])
            q=softmax(w[db][u])
            modes=propose(p,q,randomstream(242,'start',i),perm)
            result=run_tools(modes,menu['fields'],goal)
            keys={}
            for a in ARMS:
                seen=sorted(result[a])
                described=[table_text(menu['originals'][k],menu['columns'][k])for k in seen]
                text=message(menu['originals'],described,question_text)
                digest=htxt(text)
                keys[a]=digest
                if digest in distinct:assert distinct[digest]==text
                else:distinct[digest]=text
                counts[a].append(len(seen))
            records.append(dict(i=i,db=db,u=u,g=g,log=result,key=keys))
    records.sort(key=lambda r:r['i'])
    dst=prep(m)
    dst.mkdir(exist_ok=True)
    print('workload',m,len(records),len(set(r['db']for r in records)),len(distinct))
    print('sizes',np.quantile([len(x)for x in distinct.values()],[.5,.9,.99,1]))
    print('average calls per request',{a:np.mean(v)for a,v in counts.items()})
    print('manifest',docwrite(dst/'manifest.json',records))
    print('prompts',docwrite(dst/'prompts.json',distinct))
if __name__=='__main__':prepare(sys.argv[1])
