"""Confidence intervals for stopped_audit. Requires the stop_cdf library.

Build in the project directory using
  mkdir -p .bin
  g++ -std=c++17 -O3 -fPIC -shared src/stop_cdf.cpp -o .bin/stop_cdf.so

Given a stopped_audit.Estimate named result, compute simultaneous 95%
intervals for all predecessor counts and the current total as follows.

  inv = Inversion(Study.from_result(result))
  print(inv.intervals())
  print(inv.intervals(sides=(0,)))  # marginal for the first predecessor

Additional fixed marks, such as regressions in specific languages, can
be passed as a tuple of counts over the j verified hits. The simultaneous
interval divides the mark allowance across all targeted counts.
"""
from dataclasses import dataclass
import numpy as np
import stopped_audit as design
import stop_ci


@dataclass(frozen=True)
class Study:
    p:int
    H:int
    c:int
    C:int
    hits:tuple

    def __post_init__(self):
        if self.p not in design.LOOKS or not 0<=self.H<=self.p:raise ValueError('Invalid pilot')
        if self.p!=design.BATCH and self.H<design.THRESHOLD:raise ValueError('Pilot ended too early')
        if not self.H<=self.c<=self.H+self.r:raise ValueError('Invalid second wave')
        if not self.c<=self.C<=self.c+self.L-self.h:raise ValueError('Invalid third wave')
        if not self.hits or not all(0<=x<=self.j for x in self.hits):raise ValueError('Invalid marks')

    @classmethod
    def from_result(cls,result,counts=None):
        v=result.successes if counts is None else counts
        return cls(result.p,result.H,result.c,result.C,tuple(map(int,v)))

    @property
    def R(self):return design.N-self.p
    @property
    def r(self):return self.R-self.L
    @property
    def L(self):return design.length(self.p,self.H)
    @property
    def h(self):return design.reserve(self.L,self.c)
    @property
    def j(self):return min(self.C,self.h//design.W)
    @property
    def score(self):return design.total(self.p,self.H,self.L,self.c,self.h,self.C)
    def prefix(self,cut):
        lo,hi=stop_ci.quick(self.R,self.r,self.c-self.H,cut)
        return self.H+lo,self.H+hi

    mark_bounds=stop_ci.Study.mark_bounds


def threshold_pair(num,den,p,H,L,b):
    c=H+b;h=design.reserve(L,c);s=L-h
    x,z=design.total(p,H,L,c,h,c)
    y,zz=design.total(p,H,L,c,h,c+1)
    assert z==zz and y>x
    u=num*z-x*den;v=(y-x)*den
    return s,min(s+1,max(0,-((-u)//v))),max(-1,min(s,u//v))


class Inversion(stop_ci.Inversion):
    def __init__(self,study):
        self.z=study
        num,den=study.score
        p,H,L=study.p,study.H,study.L
        self.axes=np.asarray([threshold_pair(num,den,p,H,L,b) for b in range(study.r+1)],np.int32).T.copy()
        self.cache={}

    def pval(self,m):
        if m not in self.cache:
            z=self.z
            self.cache[m]=stop_ci.tails(z.R,m-z.H,z.L,*self.axes)
        return self.cache[m]
