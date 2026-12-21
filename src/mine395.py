"""Generate a library of schema-independent transformations from a one-bit archive, checking each on its source."""
from renew import verified_archive,rows,execute,partition,ROOT,read,write,sha
from treeops import parse,render,derive,transform,Bad,encode,fields,test
from streams import HOME
from school import loc
import collections,sys,os,itertools,json
OUT=HOME/'tree395'
def files():
    return [ROOT/'src'/(v+'.py')for v in ('mine395','treeops','renew','schoolscore','draftexec','sql_guard','querystats',
        'draftcheck','schoolcheck','queryreplay')]+[ROOT/'env'/'sql394.txt',ROOT/'notes'/'395_edits_pre.md',
        HOME/'manifest.json',HOME/'choices7.json',HOME/'obs7.json',loc('7',4,'audit')]
def stamp():return {p.name:sha(p)for p in files()}
def library():
    b=read(OUT/'bank.json');assert b['files']==stamp()
    return b
def mine():
    test();OUT.mkdir(exist_ok=True)
    assert not (OUT/'bank.json').exists()
    v,x,o=verified_archive('7',4)
    old=rows('7',4,('main',))['B']
    ids=v['stream'][:4311]
    made=[];count=collections.Counter();rules={}
    for u,j,y in zip(ids,old['stream'],old['bits']):
        if not y:continue
        g=o[u]['group'][1];assert j>=0 and g[j]>=0
        count['approved']+=1
        body=[x[h]['sql']for h in v['work'][u]['actions']]
        after=body[j];target=parse(after);seen=set()
        for i,before in enumerate(body):
            if g[i]<0 or g[i]==g[j]or before in seen:continue
            seen.add(before)
            count['pair']+=1
            src=parse(before)
            try:
                r=derive(src,target)
            except Bad as exc:
                count['no_'+str(exc)]+=1;continue
            out=transform(src,r)
            if not out:
                count['invalid']+=1;continue
            rules[encode(r)]=r
            made.append((u,i,j,before,after,out,encode(r)))
    assert count['approved']==2271
    print('initial',len(made),len(rules),count.most_common(18),flush=True)
    keys=[u for u in ids if any(u==l[0]for l in made)]
    actions={key:{u:None for u in keys}for key in ['old']+[k+str(j)for k in 'po'for j in range(4)]}
    for u,i,j,before,after,out,r in made:
        actions['old'][u]=after
        actions['p'+str(i)][u]=before
        actions['o'+str(i)][u]=out
    z,cost=execute(dict(v,dev=keys),actions)
    bank=collections.defaultdict(list)
    for u,i,j,b,a,out,r in made:
        def obs(key):return z[u][key][1]
        before=obs('p'+str(i));after=obs('old');now=obs('o'+str(i))
        assert before and after and before[1]!=after[1]
        if not now or now[0]!=after[0]:
            count['source_fail']+=1;continue
        count['valid']+=1
        bank[r].append(dict(u=u,db=v['work'][u]['db'],i=i,j=j,generated=out))
    data=[dict(op=rules[k],uses=bank[k],kind=fields(rules[k]))for k in sorted(bank,key=lambda r:(-len(bank[r]),r))]
    print('patterns',collections.Counter(g['kind']for g in data for p in g['uses']).most_common(15))
    for n in (1,2,3,5,10):
        group=[v for v in data if len({x['db']for x in v['uses']})>=n]
        print('support',n,len(group),sum(len(h['uses'])for h in group),len({g['u']for h in group for g in h['uses']}))
    for d in data[:7]:print('rule',len(d['uses']),encode(d['op'])[:240])
    print('verified',count['valid'],count['source_fail'],cost,write(OUT/'bank.json',dict(files=stamp(),rules=data,cost=cost,counts=dict(count))))
if __name__=='__main__':mine()
