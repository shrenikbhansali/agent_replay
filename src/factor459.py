"""Exploratory 2x2x2 contrasts on the graded transfer outputs of 448. No new fitting."""
from board448 import OUT,ROOT,SEEDS,SIZES,read,sha,write
from querystats import dump
import csv,itertools,numpy as np
from pathlib import Path

def run():
    source=OUT/'results'
    f=read(source/'complete.json')
    assert all(sha(source/k)==v for k,v in f['files'].items())
    d=OUT/'factor459'
    d.mkdir(exist_ok=True)
    with open(source/'tasks.csv') as file:db=np.array([v['db'] for v in csv.DictReader(file)])
    assert len(db)==1244 and len(set(db))==28
    for s in SIZES:
        y={}
        for k in SEEDS:
            with np.load(source/f'cases{s}_{k}.npz') as data:
                for c in map(''.join,itertools.product('FDM','HM','VS')):
                    for op in ('raw','flat','always'):
                        y[k,c,op]=data[c+'_'+op].astype(float)
        fx={}
        for op in ('raw','flat','always'):
            for a,b in ('DM','FD','FM'):
                def delta(k,v,m):return y[k,v+m+'S',op]-y[k,v+m+'V',op]
                def diff(k,v):return delta(k,v,'M')-delta(k,v,'H')
                for k in SEEDS:
                    fx[f'{op}_{b}-{a}_{k}']=diff(k,b)-diff(k,a)
                fx[f'{op}_{b}-{a}']=np.mean([fx[f'{op}_{b}-{a}_{k}'] for k in SEEDS],0)
            for v in 'FDM':
                for m in 'HM':
                    fx[f'{op}_{v}{m}']=np.mean([delta(k,v,m) for k in SEEDS],0)
                fx[f'{op}_{v}']=np.mean([diff(k,v) for k in SEEDS],0)
        B=dump(d,'size'+s,db,np.ones(len(db),bool),fx)
        for z in B:
            if z.startswith('raw') or z in ('flat_M-D','always_M-D'):
                print(s,z,*[round(100*B[z][k],3) for k in ('mean','low','high')])
    write(d/'manifest.json',dict(code=sha(Path(__file__)),source=sha(source/'complete.json'),
         output={p.name:sha(p) for p in d.glob('*.csv')}))
if __name__=='__main__':run()
