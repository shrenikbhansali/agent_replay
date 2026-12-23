"""Keep the pinned Mistral tokenizer and set a smaller forward microbatch budget on H200."""
import sqlite3,os,sys
import student1154 as s
if __name__=='__main__':
    import cxlearn938 as l
    train=l.train
    pins=s.pins
    def low_memory(r,*args,**kwargs):
        assert r.name=='ms24'
        r.budget=2560
        return train(r,*args,**kwargs)
    def sources(*args):
        return {**pins(*args),'src/mistral1154.py':s.sha(s.Path(__file__))}
    l.train=low_memory
    s.pins=sources
    if sys.argv[1]=='check':s.run(sys.argv[3:],sys.argv[2],True)
    else:s.run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
