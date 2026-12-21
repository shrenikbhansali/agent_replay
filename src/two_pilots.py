"""Symbolic verification and finite budget bound table for the two-pilot example."""
from stats_io import *
import sympy as sp
from finite import population_rate


def main():
    u,v=sp.symbols('u v')
    z=sp.sqrt(2);b=z-1
    p=[1-1/z,sp.Rational(1,2),1/z]
    m=0;n=0
    for i,a in enumerate([1-u,u]):
        for j,c in enumerate([1-v,v]):
            q=p[i+j]
            m+=a*c*(u/q+b*b*v/(1-q))/4
            n+=a*c*(b*b*(1-u)/q+(1-v)/(1-q))/4
    assert sp.simplify(n-m.subs({u:1-v,v:1-u},simultaneous=True))==0
    A=sp.Matrix([[0,(3*z-4)/8,sp.Rational(3,2)-z],
          [(2+z)/8,sp.Rational(3,8),(10-5*z)/8],[sp.Rational(1,2),1-3*z/8,sp.Rational(1,2)]])
    basis=lambda u:sp.Matrix([(1-u)**2,2*u*(1-u),u*u])
    assert sp.simplify((basis(u).T*A*basis(v))[0]-m)==0
    assert all(0<=x<=sp.Rational(1,2) for x in A)
    print('Bernstein expansion and bounds verified',A)
    N=4096;B=64
    r=1/(1+sp.sqrt(sp.Rational(B//2*(N-1),N-B//2)))
    lo=sp.sqrt(1+b*b)*r/2
    hi=1/(z*(1+sp.sqrt(B-2)))
    assert lo>sp.Rational(810,10000)>sp.Rational(797,10000)>hi
    print('batch lower',lo,lo.evalf(14),'two-pilot upper',hi,hi.evalf(14))
    a,f,n=sp.symbols('a f n',positive=True)
    r1=(n-f)**2/n**2*a/((a+1)*(a+f))+(n-f)/n**2*a/(a+1)
    r2=a*(n-f)*(n+a)/(n*n*(a+1)*(a+f))
    assert sp.simplify(r1-r2)==0
    assert sp.factor(sp.diff(r2,f,2)).is_positive
    assert sp.factor(sp.diff(r2,f)).is_negative
    print('posterior variance, monotonicity and convexity verified')
    rows=[]
    for N in [512,1024,2048,4096,5000,10000,10**8]:
        for B in [4,8,12,16,24,32,40,48,56,64,80,96,128,192,256,384,512,768,1024,2048,4096,8192,16384,65536]:
            if B>=2*N:continue
            batch_lower=math_sqrt1b()*population_rate(N,B//2)/2
            upper=1/(np.sqrt(2)*(1+np.sqrt(B-2)))
            rows.append(dict(N=N,B=B,batch_lower=batch_lower,two_upper=upper,
                      margin=batch_lower-upper,strict=bool(batch_lower>upper)))
    write('two_pilots.csv',rows)


def math_sqrt1b():return np.sqrt(1+(np.sqrt(2)-1)**2)


if __name__=='__main__':main()
