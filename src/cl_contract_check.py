"""Verify compatible histories, exact prompt equality and all validity sets."""
from cl_contract import *
from cl_reopen_check import parse,history,POOL,HIST,current
from collections import Counter
import json
def check(s):
    stable=None
    for h in HIST:
        t=history(s,h,'other')
        ref,=[x for x in csv.DictReader(open(POOL/'proof.csv')) if int(x['seed'])==s and int(x['h'])==h and x['k']=='other']
        assert fp(t)==ref['fp']
        a=[(x,y,0,r,tag) for i,(x,y,_,r,tag)in enumerate(t)if i%32>=16]
        assert len(a)==9216
        if stable is None:stable=a
        assert a==stable
    assert all(parse(x)[0]<2 for x,*_ in stable)
    if logA(s).exists():assert fp(stable)==fp(load(logA(s)))
    else:logA(s).write_text(json.dumps(stable,ensure_ascii=False))
    b=current(s); assert b==load(logpath(s))
    q={(t['g'],t['en']):t['y'] for t in b}
    ref=plain.rows(s,'nondefault')
    assert fp(ref)==plain.spec(s,'nondefault')['train']
    for k in TYPES:
        t,m=exercises(s,k)
        assert len(t)==256*size(k)
        u=[x for i,x in enumerate(t)if i%size(k)<16]
        st=[x for i,x in enumerate(t)if i%size(k)>=16]
        assert u[:2048]==ref[:2048]
        if k=='anchor':
            assert u==ref[:4096]
            fixed=st
        else:
            if k!='solo':assert st==fixed
            if k=='sequence':common=u
            assert u==common
            used=Counter()
            for j,book in enumerate(m.reshape(512,3,4)):
                v=u[2048+j*4:2052+j*4]
                g,en,live,board=parse(v[0][0])
                assert live and not board and v[0][1]==q[g,en]
                table=[]
                for row in v[1:]:
                    f,ex,bm,board=parse(row[0]);assert f==g and ex==en and bm
                    assert row[1]==-1 and set(board)==set(names(g))
                    table.append(board)
                assert len({tuple(d)for d in table})==1
                assert np.array_equal(book,[list(t.values())for t in table])
                col={tuple(d[t]for d in table)for t in names(g)}
                assert len(col)==4 and all(set(x)=={0,1,2}for x in col)
                used[g,en]+=1
            assert len(used)==256 and set(used.values())=={2}
        yield dict(arm=k,seed=s,train=fp(t),rows=len(t),book=fp(m.tolist()),logA=sha(logA(s)),logB=sha(logpath(s)))
if __name__=='__main__':
    PLAN.mkdir(exist_ok=True,parents=True)
    rows=[x for s in SEEDS for x in check(s)]
    with PROOF.open('w')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('verified',sha(PROOF),len(rows))
