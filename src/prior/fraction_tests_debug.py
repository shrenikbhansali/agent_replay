"""Cross-check inverse information, pointwise-unbiased perspective and cone dual."""
from stats_io import *
from menu import Kind,pair_channel
import fraction_diagnostic as fc
import fraction
import local_game as lg


def torus(b):
    A=pair_channel(np.ones((2,2),bool))
    z=np.array([[-1.,0.],[0.,-1.],[0.,1.],[1.,0.]])
    return [Kind(A,z*np.array([1.,b])),Kind(A,z*np.array([b,1.]))]


def main():
    rng=np.random.default_rng(71)
    h=0
    for k in (2,3,5):
        for v in range(12):
            A=rng.exponential(size=(k+1,8))
            A/=A.sum(0)
            p=rng.dirichlet(np.ones(8))
            q=rng.uniform(.0001,.9999,size=k+1)
            kind=Kind(A,rng.normal(size=(8,k)))
            risk,h0,z=fc.model_term(kind,p,q,True)
            lower=fc.model_term(kind,p,q+(1-q)/2)
            assert np.max(lower-risk)<1e-8
            assert np.allclose(risk,p@fc.risk_table(kind,q,h0*(1-q)[:,None]))
            h+=1
    print('direct checks',h)
    rows=[]
    for rec in csv_rows(RES/'fraction_cert.csv'):
        a=float(rec['alpha']);b=float(rec['weight'])
        t=torus(b)
        u=float(rec['agree1'])
        v=float(rec['differ2'])
        p=[np.array([u,1-u,1-u,u])/2,np.array([1-v,v,v,1-v])/2]
        m=[t0.A@p0 for t0,p0 in zip(t,p)]
        x=fc.evaluate(t,[.5,.5],m,a,p)
        print(a,x)
        assert abs(x['Q_sq']-float(rec['Qsq_lo']))<3e-6
        assert float(rec['Csq_lo'])<=x['C_upper']+2e-6 and float(rec['Csq_hi'])>=x['C_sq']-2e-6
        assert x['G_sq']>=float(rec['Csq_lo'])-2e-6
        for j,q in enumerate([float(rec['q1']),2*a-float(rec['q1'])]):
            r=u if j==0 else 1-v
            target=np.array([fraction.phi(r,q),fraction.phi(1-r,q)])*np.array([1.,b*b])[::1 if j==0 else -1]
            assert np.allclose(fc.model_term(t[j],p[j],np.repeat(q,4)),target)
        rows.append(dict(test='binary',alpha=a,**x))
    for i in range(10):
        if i%2:
            A=pair_channel(np.ones((3,3),bool))
        else:
            A=rng.exponential(size=(4,9))
            A/=A.sum(0)
        t=[Kind(A,rng.uniform(-1.,1.,size=(9,2))) for _ in range(2)]
        w=rng.dirichlet(np.ones(2))
        laws=[rng.dirichlet(np.ones(9)) for _ in range(2)]
        if i%3==0:
            laws[0][2:5]=0.
            laws[0]/=laws[0].sum()
        ms=[A@p for p in laws]
        a=[.02,.1,.25,.50,.90][i//2]
        x=fc.evaluate(t,w,ms,a,laws)
        print(i,a,x['Q_sq'],x['C_sq'],x['G_sq'])
        rows.append(dict(test='random'+str(i),alpha=a,**x))
    write('fraction_tests_diagnostic.csv',rows)
    print('checks passed',len(rows))


if __name__=='__main__':main()
