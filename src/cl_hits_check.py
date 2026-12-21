"""Validate simulated release outcomes, source grouping, exposure and stochastic paired histories."""
from cl_hits import *
from cl_delta_report import DEST,save
from itertools import combinations
def checks(s):
    count=Counter();summary=[]
    domain=order(s)
    seen=set()
    for a,b in combinations('ABC',2):
        u=ids(s,a);v=ids(s,b)
        for key in (lambda t:t['source'].split('#')[0],lambda t:t['entity'],lambda t:(t['offer'],t['q'])):
            assert set(map(key,[db()[i]for i in u])).isdisjoint(key(db()[i])for i in v)
    for c in 'ABC':
        for d in SERVICES:
            pool=ids(s,c,(d,))
            x=dict(seed=s,split=c,domain=d,n=len(pool),entities=len({db()[i]['entity']for i in pool}),
                   first=sum(db()[i]['truth']==0 for i in pool),
                   ambiguity=sum(len(set(db()[i]['observed']))==1 for i in pool),
                   yes=sum(db()[i]['y']for i in pool),
                   overlap=sum(norm(db()[i]['q'])in {norm(db()[a]['q'])for a in ids(s,'A')}for i in pool))
            assert min(x['n'],x['first'],x['n']-x['first'])>0
            summary.append(x)
    warm=rehearsal(s,-1)
    assert len(warm)==B*W
    allrows={}
    for j,t in enumerate(db()):
        k=t['truth'];b=t['observed'];y=t['y']
        assert b[k]==y
        assert len(candidates(b,y))==1+int(b[0]==b[1])
        for style in range(2):
            for v in BOARDS:
                txt=text(j,v,style)
                assert allrows.setdefault(txt,(j,v))==(j,v)
                if v:assert all((name.replace('_',' ')+' = '+('no','yes')[value]) in txt for name,value in zip(FIELDS[t['domain']],v))
        if len(set(b))==1:
            for v in ((0,1),(1,0)):
                assert {v[z]for z in candidates(b,y)}=={0,1}
        for val in (0,1):
            for v in BOARDS[1:]:
                m=episode('force',b,y,-1,True,v,val)[1]
                assert all(m[0][z]==m[1]for z in candidates(b,y))
        for pick in (0,1):
            sign=(1.,0.) if pick==1 else (0.,1.)
            assert select(b,y,'probe',sign,1-pick)==(pick if len(set(b))==1 else k)
    assert len(allrows)==488*10
    def check_prior(ar):
        for x,y,i,g,h in ar:
            assert partition(s)[i]=='A' and allrows[x][0]==i and supervise(i,allrows[x][1])==y
    check_prior(warm)
    print(s,fp(partition(s)),order(s),'cases',Counter(partition(s)), 'B seen q',sum(z['overlap']for z in summary if z['split']=='B'))
    details=[]
    for h in range(3):
        log=schedule(s,h)
        assert len(log)==N*6
        for i,hit,replay,b,y in log:
            assert (i in seen)==hit
            assert partition(s)[i]=='B'
            assert db()[i]['domain']in order(s)[:h+1]
            assert replay==(db()[i]['domain']in order(s)[:h])
            seen.add(i)
            count[i]+=1
        def labels(k):return [v[1]for v in methods[k]]
        def prompts(k):return [v[0]for v in methods[k]]
        methods={k:simulated(s,h,k)for k in ARMS}
        for k,rows in methods.items():
            assert len(rows)==N*B
            check_prior(v for v in rows if v[3]=='A')
            invalid=0;events=Counter();tools=Counter()
            for x,y,i,m,w in rows:
                j,t=allrows[x]
                assert i==j
                if m=='A':continue
                assert i in seen and (w=='tool')==bool(t)
                events[i]+=1;tools[i]+=int(bool(t))
                invalid+=int(supervise(i,t)!=y)
            if k not in ('hold','uniform','probe'):assert invalid==0,(s,h,k,invalid)
            expected=Counter(i for i,hit,*_ in log if not hit or k!='skip')
            assert events==Counter({i:n*2 for i,n in expected.items()})
            actual=sum(tools.values())
            if k in ('hit','skip'):assert actual==sum(not x[1]for x in log)
            else:assert actual==len(log)*{'live':2,'remove':0}.get(k,1)
            details.append(dict(seed=s,step=h,service=domain[h],arm=k,hash=fp(rows),events=len(log),initial=sum(not x[1]for x in log),
                                 tools=actual,invalid=invalid))
        assert labels('hit')==labels('record')==labels('live')==labels('hold')==labels('remove')
        assert prompts('hold')==prompts('force')
        assert prompts('probe')==prompts('uniform')==prompts('truth')
    assert set(count)==set(ids(s,'B'))and min(count.values())>1
    print('visits',sum(count.values()),min(count.values()),max(count.values()),'hits',sum(count.values())-len(count))
    return summary,details
if __name__=='__main__':
    print('db',fp(db()),'tests',fp(questions()),fp(questions(1)))
    v=[];w=[]
    for s in SEEDS:
        a,b=checks(s);v.extend(a);w.extend(b)
    save(DEST/'sgd/partition.csv',v);save(DEST/'sgd/checks.csv',w)
    print('checked',len(w),'histories')
