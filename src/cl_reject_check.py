"""Check explicit rejection support and the independence of private history."""
from cl_reject import *
def check(s):
    recent={(q['g'],q['en']):q['y']for q in load(logpath(s))}
    for k in TYPES:
        t,m=exercises(s,k)
        v,c=parent.exercises(s,source_kind(k))
        assert np.array_equal(c,m)and fp(m.tolist())==parent.spec(s,source_kind(k))['book']
        if k=='joint':common=t
        if k=='marginal':assert t==common
        w=size(k)
        assert v[:128*w]==t[:128*w]
        for b in range(128):
            d=t[128*w+(w+8)*b:128*w+(w+8)*(b+1)]
            assert d[:w]==v[w*(128+b):w*(129+b)]
            for i,(x,y,j,r,tag)in enumerate(d[w:]):
                g,en,live,board=parse(x)
                assert tag=='extra'and recent[g,en]==y and d[i//2*4][2]==j
                assert parse(d[i//2*4][0])[:2]==(g,en)
                if k=='duplicate':assert live and not board
                elif i%2==0:assert live and set(board)==set(names(g^1))
                else:assert not live and set(board)==set(names(g))
                for key in names(g):
                    assert (board.get(key,y)if live else y)==y
        yield dict(arm=k,seed=s,train=fp(t),rows=len(t),book=fp(m.tolist()),logA=sha(logA(s)),logB=sha(logpath(s)))
if __name__=='__main__':
    rows=[x for s in SEEDS for x in check(s)]
    with PROOF.open('w')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('verified',sha(PROOF),len(rows))
