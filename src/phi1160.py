"""Replicate fixed-count practice on Phi-4 with the same 2304 microbatch budget as the Phi specialists."""
import sqlite3,os,sys
import mix1160 as mix
from mix1160 import s,sha,ROOT,Path
if __name__=='__main__':
    import cxlearn938 as l
    mix.configure()
    pins=s.pins;init=l.init
    def smaller(m,*args,**kwargs):
        assert m=='phi14'
        r=init(m,*args,**kwargs);r.budget=2304
        return r
    def sources(*args):return {**pins(*args),'src/phi1160.py':sha(Path(__file__))}
    s.pins=sources;l.init=smaller
    if sys.argv[1]=='check':s.run(sys.argv[3:],sys.argv[2],True)
    else:s.run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
