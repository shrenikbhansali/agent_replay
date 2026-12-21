"""Unknown-cap batch protocols, checked against ordered finite populations."""
import itertools,collections,math,unittest
from fractions import Fraction
import numpy as np
import batches as b
import batch_moments as a
import dense


class Order:
    """Identity order plus equally weighted choice of any permitted subset."""
    def __init__(self,rank=0):
        self.rank=rank;self.num=1
    def permutation(self,n):return np.arange(n)
    def choice(self,v,size,replace):
        assert not replace
        ways=list(itertools.combinations(v,size))
        self.num=len(ways)
        return np.asarray(ways[self.rank],dtype=np.int64)


def sample(arr,W,rounds):
    x=arr==2;y=arr!=0
    def run(s):
        return b.audit(len(arr),lambda i:y[i],[lambda i:x[i]],s,rounds,[W])
    rng=Order();init=run(rng)
    values=[init]+[run(Order(rank)) for rank in range(1,rng.num)]
    assert all(v.cost<=len(arr) and v.rounds<=rounds for v in values)
    errors=np.array([v.count[0]-np.sum(arr==1) for v in values])
    return errors.mean(),(errors**2).mean()


def hyper(n,m,s):
    den=math.comb(n,int(s))
    for c in range(max(0,s-n+m),min(m,s)+1):
        yield c,math.comb(m,c)*math.comb(n-m,s-c)/den


def analytical(n,m,t,W,B):
    if B==1 or B==3 and n<2*W+1 or B==4 and b.pilot(n,W)==0:
        s=n//(W+1)
        return 0.,t*(n-t)*(n-s)/(s*(n-1))
    v=bias=0.
    if B==2:
        d=b.two_parameters(n,W)
        for c,p in hyper(n,m,n-d):
            loss,z=a.two_mse(n,m,t,W,d,c)
            bias+=p*z.item();v+=p*loss.item()
    elif B==3:
        L,d,alpha=b.three_parameters(n,W)
        for c0,p in hyper(n,m,n-L):
            h=int(b.three_reserve(W,L,d,alpha,c0))
            for y,q in hyper(L,m-c0,L-h):
                loss,z,_=a.three_mse(n,m,t,W,L,d,c0,h,y)
                bias+=p*q*z.item();v+=p*q*loss.item()
    elif B==4:
        size=b.pilot(n,W)
        for H,p in hyper(n,m,size):
            if H/size<=b.threshold(n):
                L=int(b.tail_size(n,W,size,H))
                for z,q in hyper(n-size,m-H,n-size-L):
                    c=z+H;h=int(b.sparse_reserve(n,W,H,L,c))
                    for f,r in hyper(L,m-c,L-h):
                        loss=a.sparse_mse(m,t,L,h,c,f,min(h//W,c+f))
                        v+=p*q*r*loss.item()
            else:
                for f,q in hyper(m,t,H):
                    r=float(b.rate(H/size,[f/H],n,W))
                    s=int(b.screen_size(n,W,size,H,r))
                    cap=(n-size-W*H-s)//W
                    for c,g in hyper(n-size,m-H,s):
                        loss=a.prefix_mse(n-size,m-H,t-f,s,c,min(c,cap),raw=s==1)
                        v+=p*q*g*loss.item()
    return bias,v


class Tests(unittest.TestCase):
    def test_orders(self):
        worst=count=0
        for n,W in [(n,1) for n in range(2,8)]+[(5,2),(6,2),(7,2),(8,2),(7,3)]:
            for B in [2,3,4]:
                y=collections.defaultdict(list)
                for seq in itertools.product(range(3),repeat=n):
                    key=n-seq.count(0),seq.count(1)
                    y[key].append(sample(np.asarray(seq),W,B))
                    count+=1
                for (m,t),values in y.items():
                    direct=np.mean(values,axis=0)
                    formal=analytical(n,m,t,W,B)
                    err=max(abs(direct-formal))
                    worst=max(worst,err)
                    self.assertLess(err,3.e-12,msg=(n,W,B,m,t,direct,formal))
                    if B==4:self.assertAlmostEqual(direct[0],0.,places=12)
        print('Exhaustive orders',count,'max difference',worst)

    def test_uniform(self):
        """Available to act on no unpurchased bits. Check all masks and charges."""
        rng=np.random.default_rng(7911)
        for n in [3,4,5,7,8,15,59,189,308,1145,10001]:
            for w in [(1,),(1,1),(2,3),(7,13),(2,)*7]:
                if sum(w)>=n:continue
                for e in [0,.001,.02,.14,.98,1]:
                    for B in [1,2,3,4]:
                        data=(rng.random((len(w)+1,n))<e).astype(int)
                        seq=rng.integers(2**32)
                        def play(grid):
                            g=b.requests(n,w,np.random.default_rng(seq),B)
                            seen=np.zeros_like(grid,bool)
                            sizes=[];price=0
                            try:
                                req=next(g)
                                while True:
                                    price+=len(req.current)+sum(w)*len(req.previous)
                                    self.assertLessEqual(price,n)
                                    self.assertFalse(seen[0,req.current].any())
                                    self.assertFalse(seen[1:,req.previous].any())
                                    self.assertEqual(len(set(req.current)),len(req.current))
                                    self.assertEqual(len(set(req.previous)),len(req.previous))
                                    seen[0,req.current]=1;seen[1:,req.previous]=1
                                    sizes.append((req.current.tolist(),req.previous.tolist()))
                                    req=g.send((grid[0,req.current],grid[1:,req.previous]))
                            except StopIteration as done:
                                res=done.value
                                self.assertEqual(res.cost,price)
                                self.assertEqual(res.rounds,len(sizes))
                                self.assertLessEqual(len(sizes),B)
                                return res.count,seen,sizes
                        value,seen,sizes=play(data)
                        other,again,used=play(np.where(seen,data,1-data))
                        self.assertEqual(used,sizes)
                        np.testing.assert_array_equal(other,value)
                        np.testing.assert_array_equal(again,seen)

    def test_slope(self):
        """Compare the max of convex curves to stationary and crossing points."""
        rng=np.random.default_rng(6171)
        for k in [1,2,4,6]:
            for W in [k,3*k,20]:
                n=7000
                x=np.r_[rng.uniform(size=48),0.,1.,.3]
                v=rng.uniform(size=(len(x),k));v[-1,:]=1.
                sol=b.rate(x,v,n,W)
                for xx,uu,r in zip(x,v,sol):
                    A=W*xx**2*(1-xx)*uu**2
                    D=xx*uu*(1-uu)
                    E=(W*xx-1)*D
                    pts=[b.min_rate(n),1.]
                    for i in range(k):
                        if A[i]>0:pts.append(np.sqrt(D[i]/A[i]))
                        for j in range(i):
                            roots=np.roots([A[i]-A[j],E[i]-E[j],D[i]-D[j]])
                            pts.extend(z.real for z in roots if abs(z.imag)<1.e-10)
                    loss=lambda q:np.max(A*q+D/q+E)
                    opt=min(loss(q) for q in pts if b.min_rate(n)<=q<=1.)
                    self.assertAlmostEqual(loss(r),opt,places=11)

    def test_screen(self):
        rng=np.random.default_rng(731)
        for n in [11,25,91]:
            for _ in range(75):
                m=int(rng.integers(0,n+1));t=int(rng.integers(0,m+1))
                s=int(rng.integers(1,n+1));j=int(rng.integers(1,n+1))
                vals=np.array([a.prefix_mse(n,m,t,s,c,min(c,j),raw=s==1).item()*prob
                                for c,prob in hyper(n,m,s)])
                self.assertAlmostEqual(sum(vals),float(dense.screen(n,t,m,s,j))*n*n,places=11)

    def test_bridge(self):
        """Compare an independent shuffle with all affordable stopping states."""
        rng=np.random.default_rng(713)
        for n,m,r,W,M in [(13,6,.5,4,12),(6,0,1.,3,6),(21,19,.23,3,18),(12,12,1.,2,10),(16,6,1.,2,12)]:
            right=collections.Counter()
            for hits in itertools.combinations(range(n),m):
                done=set(hits);c=s=0
                while s+W*math.ceil(c*r)<M:
                    d=c+int(s in done)
                    if s+1+W*math.ceil(d*r)>M:break
                    c=d;s+=1
                right[s,c]+=1
            K,C,J,Z=a.draw_prefix(rng,n,np.full(90000,m),M,W,r)
            q=collections.Counter(zip(K,C))
            self.assertEqual(set(q),set(right))
            for key in q:
                p=right[key]/sum(right.values())
                self.assertLessEqual(abs(q[key]-p*len(K)),5*np.sqrt(len(K)*p*(1-p))+1)
            self.assertTrue((K+W*J+Z<=M).all())

    def test_replays(self):
        for n,old,W in [(24,[0,0],2),(1319,[100,150,200,125],20),(50000,[1010,12,290,14],2),
                        (81,[60,7,5,8],20),(150,[12,0],1),(50000,[0,1,0,0],20),
                        (50000,[300,450,12,50],20),(1200,[1199,1],8),(7,[2,2],1),
                        (8001,[121,4,3,5],2),(5000,[2,10],2)]:
            block=a.summarize(n,old,W,4096,[1917,n,W])
            self.assertTrue(all(r['max_cost']<=n for r in block))


if __name__=='__main__':unittest.main()
