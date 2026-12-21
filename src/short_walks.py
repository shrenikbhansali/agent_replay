"""Shortest complete contradictory walks on the support of an optimal adjustment."""
from collections import defaultdict,Counter,deque
import numpy as np,sys
from graph_cycles import EPS
def decompose(p,raw,key,B,margin=.5):
    h=p.gaps(raw,margin)
    fit=p.flow(raw,key,B,margin)
    k=np.array([key.k(u)for u in p.uids])[p.cases]
    graph=defaultdict(dict)
    left={};right={};rem={};mass=Counter()
    def arc(i,a,b,f):
        assert i not in left and f>EPS
        left[i]=a;right[i]=b
        graph[a][i]=b;rem[i]=float(f)
    for i in np.flatnonzero(fit.flow>EPS):
        a=int(k[i]),int(p.neg[i]);b=int(k[i]),int(p.pos[i])
        v=float(fit.flow[i])
        arc(int(i),a,b,v)
        mass[a]-=v;mass[b]+=v
    if B:
        for j,(node,value)in enumerate(sorted(mass.items()),1):
            hub=(-1,node[1])
            if value>EPS:arc(-j,node,hub,value)
            if value<-EPS:arc(-j,hub,node,-value)
    else:assert max(map(abs,mass.values()),default=0.)<1e-6
    def back(start,goal):
        cost={start:0};prev={};todo=deque([start])
        while todo:
            u=todo.popleft()
            if u==goal:break
            for edge,to in graph[u].items():
                z=cost[u]+int(edge>=0)
                if to in cost and cost[to]<=z:continue
                cost[to]=z;prev[to]=edge
                if edge>=0:todo.append(to)
                else:todo.appendleft(to)
        trace=[];u=goal
        while u!=start:
            trace.append(prev[u]);u=left[prev[u]]
        return list(reversed(trace))
    flows=np.zeros_like(fit.flow);value=0.;walks=[]
    for i in list(left):
        if i<0:continue
        while i in rem:
            circuit=[i]+back(right[i],left[i])
            f=min(rem[e]for e in circuit)
            for e in circuit:
                rem[e]-=f
                if rem[e]<EPS:
                    del graph[left[e]][e]
                    del rem[e]
            w=[e for e in circuit if e>=0]
            assert len(w)>1 and len(set(w))==len(w)
            assert np.array_equal(p.pos[w],np.roll(p.neg[w],-1))
            sw=int((k[w]!=np.roll(k[w],-1)).sum())
            assert len(circuit)==len(w)+2*sw
            profit=h[w].sum()-2*B*sw
            assert profit>=-1e-6
            flows[w]+=f;value+=profit*f
            walks.append(dict(group=w,fee=float(2*B*sw),profit=float(profit),mass=float(f)))
    assert not rem
    assert np.allclose(flows,fit.flow,atol=1e-6)and abs(fit.value-value)<1e-5
    return walks,fit
if __name__=='__main__':
    import graph_cycles
    graph_cycles.decompose=decompose
    graph_cycles.init(int(sys.argv[1]),sys.argv[2],int(sys.argv[3])if len(sys.argv)>3 else 279,sys.argv[4]if len(sys.argv)>4 else 'both','t')
