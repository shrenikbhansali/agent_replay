"""Check with exhaustive code enumeration and an independent gradient implementation."""
from cl_balance import *
from cl_reopen_check import parse
from cl_balance_loss import torch,objective
from itertools import product,combinations
from collections import Counter
def properties(m):
    assert len({tuple(col)for col in m.T})==4
    assert all(len(set(col))>=2 for col in m.T)
    return [np.count_nonzero(m[:,i]!=m[:,j])for i,j in combinations(range(4),2)]
def enumerate_books():
    n=0
    for code in permutations(permutations(range(3)),4):
        v=np.array(code).T
        dist=properties(v)
        assert min(dist)==2
        big=np.concatenate([v,(v+1)%3])
        for pos in ([0,1,5],[3,4,2]):
            u=big[pos]
            assert properties(u)==dist
            hist={tuple(sorted(col))for col in u.T}
            assert len(hist)>=2
            assert all(len(set(col))==2 for col in u.T)
        n+=1
    assert n==360;print(n,'designs',flush=True)
def check(s):
    w,b=training(s);ref,_=source.exercises(s,'anchor')
    q={(t['g'],t['en']):t['y']for t in load(logpath(s))}
    assert len(w)==BATCH*256 and b.shape==(256,2,6,4)
    counts=Counter()
    for i in range(256):
        block=w[i*BATCH:(i+1)*BATCH]
        assert block[18:]==ref[32*i+16:32*i+32]
        for j in range(2):
            group=block[9*j:9*(j+1)]
            g,en= parse(group[0][0])[:2];counts[g,en]+=1
            ids=None
            for r,(x,y,idx,role,t)in enumerate(group):
                f,txt,live,board=parse(x)
                assert (f,txt)==(g,en)
                if r<6:
                    if ids is None:ids=list(board)
                    assert live and y==-1 and list(board)==ids and set(board)==set(names(g))
                    assert list(board.values())==b[i,j,r].tolist()
                else:
                    assert y==q[g,en] and all((board.get(v,y)if live else y)==y for v in names(g))
                    if r==6:assert live and not board
                    if r==7:assert live and set(board)==set(names(g^1))
                    if r==8:assert not live and set(board)==set(names(g))
            mat=b[i,j]
            assert np.array_equal(mat[3:],(mat[:3]+1)%3)
            assert all(sorted(col)==[0,1,2]for col in mat[:3].T)
            assert len({tuple(a)for a in mat[:3].T})==4
    assert len(counts)==256 and set(counts.values())=={2}
    return dict(seed=s,train=fp(w),book=fp(b.tolist()),rows=len(w),logA=sha(logA(s)),logB=sha(logpath(s)))
def verify(s):
    rows,codes=training(s)
    for t in (0,13,255):
        ids=[a[1]for a in rows[BATCH*t:BATCH*(t+1)]]
        y=torch.tensor(ids);b=torch.tensor(codes[t])
        z=torch.randn(BATCH,3,dtype=torch.float64).requires_grad_()
        for k in TYPES:
            v=objective(k,b,z,y)
            p=z.detach().softmax(-1)
            target=torch.zeros_like(p)
            for i,y0 in enumerate(ids):
                if y0!=-1:target[i,y0]=1
            for j in (0,1):
                mat=b[j]
                if k=='marginal':
                    for i,r in enumerate(mat):
                        ix=9*j+i
                        allow=list(set(r.tolist()));target[ix,allow]=z[ix,allow].detach().softmax(0)
                    continue
                for pos in (([0,1,2],[3,4,5])if k=='balanced'else([0,1,5],[3,4,2])):
                    choices=[a for a in product(range(3),repeat=3)if a in list(zip(*mat[pos].tolist()))]
                    assert len(choices)==4
                    score=z[9*j:9*j+6].detach()
                    if k=='centered':score=score-score.mean(0)
                    values=torch.tensor([sum(score[i,a]for i,a in zip(pos,path))for path in choices],dtype=torch.float64)
                    for path,q in zip(choices,values.softmax(0)):
                        for i,a in zip(pos,path):target[9*j+i,a]+=q
            grad=torch.autograd.grad(v,z)[0]
            assert (grad-(p-target)/BATCH).abs().max()<1e-12
if __name__=='__main__':
    torch.manual_seed(190);torch.set_num_threads(1)
    enumerate_books()
    out=[check(s)for s in SEEDS]
    for s in SEEDS:verify(s)
    with PROOF.open('w')as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    print('verified',sha(PROOF))
