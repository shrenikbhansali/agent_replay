"""Re-evaluate the Zephyr panel with the original independent family loop and a joint-validity check."""
from zephyr473 import ROOT,OUT,paths,load,sha,read,write,SEEDS,Path
from grade469 import dump,csvfile
import grade469 as loop
import numpy as np,os
def run():
    lock=OUT/'seal.json';grade=read(OUT/'graded.json');s=read(lock)
    assert grade['lock']==sha(lock)and all(sha(OUT/k)==v for k,v in grade['files'].items())
    assert s['files']==paths()and sha(OUT/'responses.json')==s['digest']
    doc=load();rows=read(OUT/'responses.json')
    expected=['B3731']+[v+str(k)for v in 'DM'for k in SEEDS]
    assert set(expected)==set(rows)
    # Reuse the original 469 evaluation, changing only its model roster in this process.
    loop.ARMS=expected
    z=loop.runall(doc,rows)
    y=np.load(OUT/'cases.npz',allow_pickle=False)
    assert list(z['ids'])==list(y['ids']) and list(z['variants'])==list(y['variants'])
    for i,k in enumerate(expected):
        j=list(y['arms']).index(k)
        for x in ('weak','out'):assert np.array_equal(z[x][i],y[x][j])
    T=np.array([0,1,0,1,0,0,1,1])
    hp=z['out']==T;v=z['out']>=0
    stats=[];effects={};a,b=np.arange(1,4),np.arange(4,7)
    for name,c in zip(('U','L','agree','conflict'),([0,1],[2,3],[4,7],[5,6])):
        joint=(v[a]&v[b])[:,:,c]
        d=hp[a][:,:,c];m=hp[b][:,:,c];diff=d.astype(int)-m
        stats.append(dict(task=name,n=d.size,joint=int(joint.sum()),D=int(d.sum()),M=int(m.sum()),
             jointD=int((d&joint).sum()),jointM=int((m&joint).sum()),inexact=int((diff*~joint).sum())))
        for n,x in dict(both_valid=joint,gap=diff,both_gap=diff*joint,only_gap=diff*~joint).items():
            effects[name+'_'+n]=x.mean(axis=(0,2))
    dest=OUT/'audit';dest.mkdir(exist_ok=True)
    dump(dest,'effects',z['op'],np.ones(120,bool),effects)
    csvfile(dest/'rates.csv',stats)
    print('independently iterated',hp.size,stats)
    print('receipt',write(dest/'audit.json',dict(output=sha(OUT/'graded.json'),code=sha(Path(__file__)),
        evaluator=sha(Path(loop.__file__)),n=hp.size,files={p.name:sha(p)for p in sorted(dest.glob('*.csv'))})))
if __name__=='__main__':
    os.umask(0o077);run()
