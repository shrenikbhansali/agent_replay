"""Memory-limited Phi-4 fits, smaller microbatches inside the unchanged updates."""
import sqlite3,os,sys
import student1154 as s
if __name__=='__main__':
    import cxlearn938 as l
    init=l.init
    pins=s.pins
    def low_memory(m,*args,**kwargs):
        assert m=='phi14'
        r=init(m,*args,**kwargs)
        r.budget=2304
        return r
    def sources(*args):
        return {**pins(*args),'src/micro1154.py':s.sha(s.Path(__file__))}
    l.init=low_memory
    s.pins=sources
    if sys.argv[1]=='check':s.run(sys.argv[3:],sys.argv[2],True)
    else:s.run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
