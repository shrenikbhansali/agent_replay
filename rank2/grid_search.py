"""Local exchanges proposing shorter exact-certifiable reporting tables."""
import json,os,sys,time
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from rank2.short_table import design,weights,verify

class Search:
    def __init__(self,t,digits=2):
        self.t=t
        self.W=np.array([weights(t,k) for k in range(1,t+1)],float)
        self.digits=digits
        self.eps=0.5*10**(-digits-2)
        self.n=0
    @lru_cache(maxsize=200000)
    def value(self,nodes,k):
        if k in nodes:return self.eps
        self.n+=1
        W=self.W
        B=W[np.array(nodes)-1]
        z=linprog(-W[k-1],A_ub=np.r_[B,-B],b_ub=np.full(2*len(B),self.eps),
             A_eq=W[:1],b_eq=np.zeros(1),bounds=(-.5,.5),method='highs-ds',
             options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
        if not z.success:
            print('dual simplex',nodes,k,z.message,'retry interior point',flush=True)
            z=linprog(-W[k-1],A_ub=np.r_[B,-B],b_ub=np.full(2*len(B),self.eps),
                      A_eq=W[:1],b_eq=np.zeros(1),bounds=(-.5,.5),method='highs-ipm')
            if not z.success:
                print('skip unsuccessful exchange',nodes,k,z.message,flush=True)
                return np.inf
        return -z.fun
    def eval(self,nodes,order=None,current=np.inf):
        t=self.t
        if order is None:order=range(2,t+1)
        v=[]
        for k in order:
            a=self.value(nodes,k)
            if a>=current-2.e-11:return None
            v.append((a,k))
        return max(v)[0],tuple(k for a,k in sorted(v,reverse=True))
    def exchange(self,nodes,augment=True):
        # Strict local improvement. Every solution is subsequently checked by exact arithmetic.
        assert nodes==tuple(sorted(set(nodes))) and nodes[0]>=2 and nodes[-1]<=self.t
        error,order=self.eval(nodes)
        for phase in range(20):
            best=nodes
            for i in range(len(nodes)):
                left=(nodes[i-1]+1) if i else 2
                right=nodes[i+1] if i+1<len(nodes) else self.t+1
                new=set(range(left,right))
                if augment:new.update(k for k in order[:3] if k not in nodes)
                for b in sorted(new):
                    if b==nodes[i]:continue
                    trial=tuple(sorted(nodes[:i]+(b,)+nodes[i+1:]))
                    result=self.eval(trial,order,error)
                    if result is not None:
                        best=trial;error,order=result
            if best==nodes:break
            nodes=best
        return error,nodes

def seeds(t,m):
    top=Path('rank2/evidence/reporting')
    d=json.loads((top/f'short_{t}.json').read_text())
    z=[q for q in d['grid_free'] if len(q['inputs'])==m+1]
    if z:yield tuple(sorted(int(i) for i in z[0]['inputs'] if int(i)>1))
    for b in [2.,1.45]:
        yield tuple(np.rint(2+np.arange(m)+(t-m-1)*np.linspace(0,1,m)**b).astype(int).tolist())
    p=top/f'width_{t}.json'
    if p.exists():
        for r in json.loads(p.read_text())['bounds']:
            if len(r['I'])==m:yield tuple(r['I'])

def main(t,ms):
    out=Path(os.environ['RANK_PRIVATE'])/f'exchanges_{t}.json'
    search=Search(t)
    for m in ms:
        tic=time.monotonic()
        results=[]
        for start in dict.fromkeys(seeds(t,m)):
            v,nodes=search.exchange(start)
            print(t,m,'proposed',v,nodes,search.n,flush=True)
            results.append((v,nodes))
        value,chosen=min(results)
        z=design(t,list(chosen),digits=search.digits,grid=False)
        assert abs(value-z['worst_error'])<1e-7
        print(t,m,'cert',z['worst_error'],chosen,z['worst_k'],time.monotonic()-tic,flush=True)
        path=out.with_name(f'exchange_{t}_{m}.json')
        path.write_text(json.dumps({'exchange':[z]},indent=2)+'\n')
        verify(path)
if __name__=='__main__':main(int(sys.argv[1]),list(map(int,sys.argv[2:])))
