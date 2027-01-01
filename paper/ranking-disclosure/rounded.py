"""Does rounding the one extra coverage percentage change the counts?"""
from histogram_check import Panel,records,MATERIAL,Q
from coverage_counts import DEST
import gzip,json


def replay():
    old=json.loads(gzip.decompress(MATERIAL.read_bytes()))
    extra=json.loads(gzip.decompress(DEST.read_bytes()))
    lower={}
    for tag,doc,p in records():
        panel=Panel(p,old[tag]['powers'])
        n=panel.n
        u=sum(panel.c)*20000
        top=min(20000,1+2*round(10000*Q(panel.c[0],n)))*n
        assert top>=panel.c[0]*20000
        panel.n=n*20000
        panel.c=[min(top,max(0,u-i*top)) for i in range(panel.t)]
        assert sum(panel.c)==u
        for k in range(2,panel.t+1):
            if k in panel.grid:continue
            order=sorted(range(panel.j),key=lambda j:-panel.u[j][k])
            best,next_=order[:2]
            def upper(i,d):
                a=panel.initial(i,k,d)
                if f'{i},{k},{d}' in extra[tag]:
                    a=extra[tag][f'{i},{k},{d}'][0]
                return panel.outside(i,k,d,a)
            l=-upper(best,-1)-max(upper(i,1) for i in order[1:])
            g=panel.u[best][k]-panel.u[next_][k]
            assert l<=g
            lower[tag,k]=(l>0,l>=-Q(1,100),g>panel.b,g>panel.b and l>0,l>panel.b)
    print('Rounded coverage, sufficient bounds:',[sum(c) for c in zip(*lower.values())])
    assert [sum(c) for c in zip(*lower.values())]==[316,406,58,58,8]
    return lower
if __name__=='__main__':replay()
