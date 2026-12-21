"""Full path enumeration when later actions and probabilities depend on earlier successes."""
from collections import defaultdict,Counter
import itertools,random,numpy as np,math,sys
from fractions import Fraction as Q
def test(n,m,k,equal=False):
    # The tape maps earlier successful ids and stages into a fresh generation.
    rng=random.Random(f'path-{n}-{m}-{k}')
    grid=tuple(range(n));table={}
    def stage(i,H):
        if (i,H) not in table:
            z=tuple((rng.randrange(2),rng.randrange(10),Q(1,m+1-i)if equal else Q(rng.randint(1,6),7))for t in grid)
            table[i,H]=z
        return table[i,H]
    bucket=defaultdict(dict)
    for word in itertools.product(range(m+1),repeat=n):
        H=();p=Q(1)
        for i in range(m):
            z=stage(i,H);add=[]
            for t,j in enumerate(word):
                y,stamp,r=z[t]
                if j>=i:p*=r if i==j else 1-r
                if y and i==j:add.append((i,t,stamp))
            H+=tuple(add)
        bucket[H][word]=p
    assert sum(sum(w.values())for w in bucket.values())==1
    checks=0;walks=0
    for H,b in bucket.items():
        c=sum(b.values());won={t:i for i,t,s in H}
        q={};state={};left=[t for t in grid if t not in won]
        # Reconstruct the branch only from the public archive.
        for t in left:
            p=Q(1);u=[];Y=[]
            for i in range(m):
                y,_,r=stage(i,tuple(a for a in H if a[0]<i))[t]
                u.append(p*r);Y.append(y);p*=1-r
            keep=[a*(1-y)for a,y in zip(u,Y)]+[p]
            q[t]=[a/sum(keep)for a in keep]
            state[t]=(u+[p],Y)
        assert len(b)==math.prod(sum(a>0 for a in q[t])for t in left)
        labels=left[:];rng.shuffle(labels)
        pick={t:rng.sample(range(m),2)for t in left}
        total=[Q(0)for _ in left];error=Counter()
        for J,p in b.items():
            assert all(J[t]==a for t,a in won.items())
            assert p/c==math.prod(q[t][J[t]]for t in left)
            X=Q(0);walk=[]
            for h,t in enumerate(labels):
                a,alt=pick[t];u,Y=state[t]
                obs=(int(J[t]==a)-int(J[t]==alt))*u[m]/u[J[t]]
                target=int(J[t]==m)*(Y[alt]-Y[a])
                X+=obs-target;total[h]+=X*(p/c)
                if equal:
                    assert obs-target in [-1,0,1];walk.append(int(obs-target))
            if equal:error[tuple(walk)]+=p/c
            checks+=1
        assert not any(total)
        for path,p in error.items():
            # Flipping any subset of active signs preserves probability.
            for t in range(len(path)):
                assert p==error[path[:t]+(-path[t],)+path[t+1:]]
                walks+=1
    return np.array([1,len(table),len(bucket),checks,walks])
if __name__=='__main__':
    for uniform in (True,False):
        stats=sum(test(n,m,k,uniform)for m in (2,3,4)for n in (1,2,3,4,5)for k in range(6))
        print('counts',uniform,stats.tolist(),flush=True)
