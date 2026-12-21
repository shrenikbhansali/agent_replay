"""352. Storage-only recovery. Preserve all BF16 features in float32, as already used to compute logits.
The original run verifies base source hashes. Attach the extra driver and verification under storage/.
"""
import numpy as np,sys,os
from pathlib import Path
from reviewread import withreview,feature,ROOT,label,parts,sha
from drafts import read,write
def run(m,j):
    import lmcore
    make=lmcore.make_run;publish=lmcore.meta
    class Full:
        float16=np.float32
        def __getattr__(self,k):return getattr(np,k)
    feature.np=Full()
    def create(*args):
        d=make(*args);p=d/'storage'
        p.mkdir();(p/'reviewfp.py').write_bytes(Path(__file__).read_bytes())
        return d
    def record(path,obj):
        if path.name=='done.json':
            a=np.load(path.parent/'features.npz')['H']
            assert a.dtype==np.float32 and np.isfinite(a).all()
            z=a.astype(np.float16).astype(np.float32)
            n=int(np.sum(a!=z));maxerr=float(np.max(np.abs(a-z)))
            meta=dict(format='float32',n=n,maxerr=maxerr,driver=sha(path.parent/'storage'/'reviewfp.py'))
            obj=dict(**obj,storage=meta)
            print('storage',meta,flush=True)
        publish(path,obj)
    lmcore.make_run=create;lmcore.meta=record
    withreview(feature.generate,m,j)
def check(m,j):
    [p]=(ROOT/'runs').glob(label(m,j,parts(m))+'_*'+('/done.json'))
    z=read(p)['storage']
    assert z['driver']==sha(p.parent/'storage'/'reviewfp.py')==sha(Path(__file__))
    assert sha(p.parent/'features.npz')==read(p)['sha']
    h=np.load(p.parent/'features.npz')['H']
    t=h.astype(np.float16).astype(np.float32)
    assert h.dtype==np.float32 and z['n']==int(np.sum(h!=t)) and z['maxerr']==float(np.max(abs(h-t)))
    print('checked storage',p.parent.name,z)
if __name__=='__main__':
    if sys.argv[1]=='check':
        check(*sys.argv[2:])
        from querybasis import prepare
        prepare(sys.argv[2],6)
    else:run(*sys.argv[1:])
