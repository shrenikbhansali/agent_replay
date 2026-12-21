"""Independent prompt, menu, action, grouping and phase audit."""
from cl_shared import *
from cl_travel_check import checkanswers
from cl_delta_report import save
def inspect(s):
    sp=split(s);user=register(s)
    checkanswers(tests(s))
    assert test_fp(s)==original.proof(s,0,'warm')['eval']
    assert fp(sp)==original.proof(s,0,'warm')['cities']
    assert sha(FEED)==original.proof(s,0,'warm')['corpus']
    for k in ('learn','enroll','agreement','restricted','alternating'):
        v=cases(s,k)
        assert len(v)==3072
        for u,d,t,x,pair in v:
            lines=x.splitlines()
            assert lines[1]=='Traveler: '+u
            city=lines[2].removeprefix('Search: '+d+' in ')
            assert city in sp['learn' if k=='learn'else'current']
            assert x==prompt(u,d,city,pair)
            a,b=sorted(pair,key=cost)
            assert a[0]!=b[0]and a[1]<b[1]
            assert (a[2]<b[2])==(t!='dominate')
            assert a[3]+b[3]==(1 if t=='blocked'else 2)
            if k=='restricted':assert a[3]and not b[3]
            for h in (0,1):
                truth=b[0]if not a[3]or (b[3]and policy(s,h)[u,d]and t=='flex')else a[0]
                assert booking(pair,policy(s,h)[u,d])==truth and truth in x
    assert sum(x!=y for x,y in zip(cases(s,'restricted'),cases(s,'alternating')))==1536
    rows=[]
    for k in TAGS:
        want=len(training(s,0,k,'joint'))
        for h in (0,1):
            j=training(s,h,k,'joint')
            b=training(s,h,k,'shuffle')
            assert want==len(j)==len(b)==N*TOTAL*(1 if k in ('alone','warm')else 2)
            assert Counter(j)==Counter(b)and j!=b
            for start in range(0,len(j),8):
                pack=j[start:start+8]
                assert len(set(x[0].split('\nSearch: ')[1]for x in pack))==1
                assert len(set(x[2]for x in pack))==8
                expect=[4,4]if pack[0][4]=='flex'else[8]
                assert sorted(Counter(x[1]for x in pack).values())==expect
            for schedule,v in zip(SCHEDULES,[j,b]):
                paired=training(s,1-h,k,schedule)
                assert [x[0]for x in v]==[x[0]for x in paired]
                assert sum(x!=y for x,y in zip(v,paired))==(6144 if k in ('warm','replay')else 0)
                if k!='warm':
                    assert [x for x in v if x[2]in user['new']]==episodes(s,0,'enroll',schedule)
                    if k=='replay':assert [x for x in v if x[2]in user['old']]==episodes(s,h,'learn',schedule)
                rows.append(dict(seed=s,history=h,arm=k,schedule=schedule,corpus=sha(FEED),
                    rows=len(v),train=fp(v),prompts=fp([x[0]for x in v]),eval=test_fp(s),cities=fp(sp)))
    print('checked',s,len(rows),fp(rows),flush=True)
    return rows
if __name__=='__main__':
    save(PROOF,[x for s in SEEDS for x in inspect(s)])
    print('checked all',sha(PROOF))
