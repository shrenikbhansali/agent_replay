"""Hold the deployed weights and interface constant while substituting a different memory."""
import sqlite3,os,sys
import guard1157 as g
from guard1157 import s,ROOT,Path,sha
OUT=ROOT/'results/program/1161'
def run(job,args,check):
    m,parent,variant=args
    assert variant in ('empty','hash')
    pins=g.pins
    def substitute(name):
        return dict(pins(name),variant=variant,code=sha(Path(__file__)),plan=sha(ROOT/'notes/1161_pre.md'))
    g.pins=substitute
    g.OUT=OUT/variant
    if variant=='empty':s.cue=lambda intro,hist:'No suggestion.'
    else:
        select=s.a.select
        def alternative(mode,event,table):
            assert mode=='memory'
            return select('hash',event,table)
        s.a.select=alternative
    g.run([m,parent,'free','cue','120'],job,check)
if __name__=='__main__':
    if sys.argv[1]=='check':run(sys.argv[2],sys.argv[3:],True)
    else:run(os.environ['SLURM_JOB_ID'],sys.argv[2:],False)
