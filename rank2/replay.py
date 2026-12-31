"""Fast counterfactual budget experiments. Python entry point to replay.cpp."""
import ctypes as C
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import tempfile,subprocess,os
import numpy as np
from rank2.utility import prob

METHODS='pair match cross few small direct early blocks longer all mixpair blend correct halve halvepair halveearly'.split()
MEASURES=METHODS[:10]
FIELDS='winner spent completed unfinished extra'.split()

@lru_cache(None)
def lib():
    where=Path(__file__).resolve().with_suffix('.cpp')
    with tempfile.TemporaryDirectory() as d:
        so=Path(d)/'replay.so'
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared','-Wall','-Wextra',str(where),'-o',str(so)],check=True)
        x=C.CDLL(str(so))
    assert x.methods()==len(METHODS) and x.measures()==len(MEASURES)
    i=C.c_int; p=C.c_void_p
    x.bank.argtypes=[i]*5+[C.c_uint64]+[p]*7
    x.evaluate.argtypes=[i]*7+[C.c_uint64]+[p]*3+[i,p,p]
    x.bank.restype=x.evaluate.restype=None
    return x

def data(v):
    if v is None:return None
    assert v.flags.c_contiguous
    return v.ctypes.data

@dataclass
class Bank:
    values: np.ndarray
    costs: np.ndarray
    def __post_init__(self):
        assert self.values.shape==self.costs.shape
        assert self.values.dtype==np.float64 and self.costs.dtype==np.int32
        assert self.values.shape[2]==len(MEASURES)
    def runs(self,budget,seed,trials,methods=METHODS,rosters=None):
        n,r,m,j=self.values.shape
        if rosters is None:rosters=np.arange(n)[None]
        roster=np.ascontiguousarray(rosters,dtype=np.int32)
        assert np.all((0<=roster)&(roster<n))
        g,p=roster.shape
        assert 0<budget<100000 and trials>0 and methods and n*r<2**31
        selected=np.array([METHODS.index(m) for m in methods],np.int32)
        out=np.empty((g,trials,len(methods),len(FIELDS)),np.int32)
        lib().evaluate(n,j,r,trials,p,g,budget,seed,data(roster),data(self.values),data(self.costs),
                       len(methods),data(selected),data(out))
        assert out.min()>=0 and out[...,0].max()<j and out[...,1].max()<=budget*j
        return out

def bank(panel,k,seed,reps,permutations=None,cache=True):
    n,t,j=panel.s.shape
    assert 2<=k<=t<=64 and 1<j<=48 and reps>0 and n*reps<2**31
    y=np.ascontiguousarray(panel.y,dtype=np.uint8)
    s=np.ascontiguousarray(panel.cached().s if cache else panel.s,dtype=np.float64)
    same=np.ascontiguousarray(panel.same if cache else np.tile(np.arange(t),(n,1)),dtype=np.int32)
    assert np.array_equal(np.take_along_axis(y,same,axis=1),y)
    mass=np.zeros((t+1,t+1),float)
    for u in set([min(t,2*k),t]):mass[u,:u+1]=prob(u,k)
    if permutations is not None:
        permutations=np.ascontiguousarray(permutations,dtype=np.int32)
        assert permutations.shape==(n,reps,t) and (np.sort(permutations,axis=2)==np.arange(t)).all()
    vals=np.zeros((n,reps,len(MEASURES),j),np.float64)
    cost=np.zeros_like(vals,dtype=np.int32)
    lib().bank(n,t,j,k,reps,seed,*map(data,[y,s,same,mass,permutations,vals,cost]))
    return Bank(vals,cost)
