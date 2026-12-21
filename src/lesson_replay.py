"""Repeat the exact saved programs on the generating library stack and check all orders."""
import sys
from lesson_stream import *
from lesson_report import runpath,ARMS
sys.path.append(str(ROOT/'.flowdeps'))
import scipy
def verify(m,s):
    dst=runpath(m,s)
    print('checking',dst.name,sys.version,np.__version__,scipy.__version__)
    stream=source235(s)
    checks=[]
    for a in ARMS:
        log=[]
        for j in range(ROUNDS):
            k=dst/a/f'round{j+1}'
            p=np.load(k/'belief.npy')
            ref=load(k/'episodes.json')
            e,t=collect(stream[j*WIDTH:(j+1)*WIDTH],p,memory(log),s,a,j)
            diff={g:sum(x[g]!=v[g]for x,v in zip(t,ref))for g in ref[0]}
            print(a,j,diff)
            checks.append(diff)
            log.extend(restore(v['log'])for v in ref)
    assert all(not sum(q.values()) for q in checks)
    print('verified',m,s)
if __name__=='__main__':verify(sys.argv[1],int(sys.argv[2]))
