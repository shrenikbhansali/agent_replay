"""406. Find historical witnesses for the fixed grammar. Each SQL program first comes from hand401."""
from lessons398 import ready,verified_archive,BOOK,execute,ROOT,read,write,sha,OUT,parse,render,transform
from treeops import derive,encode,Bad,fields
from hand401 import hand
from collections import Counter,defaultdict
import sys,json
D=OUT/'manual406'
def inputs():
    return {p.name:sha(p)for p in [ROOT/'notes'/'406_support_pre.md',BOOK]+
            [ROOT/'src'/(t+'.py')for t in ('hand401','treeops','mine406','lessons398','schoolscore','sql_guard')]}
def known():
    b=read(D/'bank.json');assert b['files']==inputs()
    return b
def learn():
    v,x,o=verified_archive('7',4);book=ready()['book']
    ids=[u for u,t in book.items()if t['actual']]
    q={};p={};counts=Counter()
    for u in ids:
        q[u]=[book[u]['approved'][0]];p[u]=[]
        old={x[g]['sql']for g in v['work'][u]['actions']}
        for i,(bad,m)in enumerate(book[u]['actual']):
            counts['pairs']+=1
            q[u].append(bad);j=len(q[u])-1
            for z in hand(parse(bad)):
                counts['possible']+=1
                p[u].append((i,j,len(q[u])))
                q[u].append(z)
        counts['extra']+=len(set(q[u])-old)
    assert len(ids)==1088 and counts['pairs']==1495
    groups={j:{u:q[u][j]if j<len(q[u])else None for u in ids}for j in range(max(map(len,q.values())))}
    result,cost=execute(dict(v,dev=ids),groups)
    bank=defaultdict(list);rules={}
    for u in ids:
        x=result[u];target=x[0][1]
        assert target
        for i,j,l in p[u]:
            assert x[j][1]and x[j][1][1]!=target[1]
            if not x[l][1]or x[l][1][0]!=target[0]:continue
            counts['matches']+=1
            orig=parse(q[u][j]);after=parse(q[u][l])
            # The approval participates in comparison only. The fixed grammar provides both arguments.
            try:r=derive(orig,after)
            except Bad as e:
                counts['reject_'+str(e)]+=1;continue
            if transform(orig,r)!=q[u][l]:
                counts['different']+=1;continue
            assert q[u][l]in hand(orig)
            t=encode(r);rules[t]=r
            bank[t].append(dict(u=u,db=v['work'][u]['db'],i=i,generated=q[u][l]))
            counts['valid']+=1
    data=[dict(op=rules[k],uses=bank[k],kind=fields(rules[k]))for k in sorted(bank,key=lambda r:(-len(bank[r]),r))]
    counts['rules']=len(data);counts['questions']=len({x['u']for q in data for x in q['uses']})
    print('manual',cost,counts,flush=True)
    return dict(files=inputs(),cost=cost,counts=dict(counts),rules=data)
def run(arm):
    D.mkdir(exist_ok=True)
    rec=learn()
    if arm=='learn':
        assert not(D/'bank.json').exists()
        print('frozen',write(D/'bank.json',rec))
    else:
        assert arm=='repeat'and json.loads(json.dumps(rec))==known()
        print('verified',write(D/'verified.json',dict(bank=sha(D/'bank.json'),inputs=inputs())))
if __name__=='__main__':run(sys.argv[1])

