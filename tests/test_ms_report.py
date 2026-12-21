"""Dry run of finalized methods using entirely manufactured labels."""
import ms_report as ms
from ms import *
import sys
from test_ms_masks import fixture

def run(i,m):
    sid,b=divmod(i,2)
    row=fixture(sid,b,m)
    arr=np.arange(N)
    y=arr<m
    x=arr%12<5
    z=arr%12<9
    bits=np.array([y,y,x,z])
    row.update(m=m,m1=int(x.sum()),m2=int(z.sum()))
    for j,a in enumerate((x,z),1):
        row['T'+str(j)]=int((y&~a).sum())
        row['U'+str(j)]=int((a&~y).sum())
    row.update({f'n{k:03b}':int(n) for k,n in enumerate(np.bincount(y+4*x+2*z,minlength=8))})
    row={k:str(v) for k,v in row.items()}
    vals=ms.evaluate(i,row)
    records,waves=ms.simulate(i,row,bits,reps=128)
    for v in vals:
        v.update(normalized=N**3*float(v['mse'])/(2*m*m),norm_R=N**3*float(v['mse'])/(2*max(m,int(x.sum()))**2))
    assert len(ms.pool(vals))==len(vals)*3
    print('verified',i,len(vals),m,waves['waves'])

if __name__=='__main__':
    run(0,2400)
    run(20,40876)
