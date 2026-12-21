"""Re-use the original action validity, simulator and replay checks for the synchronized study."""
import sqlite3,os,sys
import paths785 as prior_impl
import matched803 as copies
from matched803 import design,ref,prev,fit,ROOT,Path,hx,sha,put,load,lib,choose,ARMS,view
from paired802 import cur
from paths785 import prior,history,game,joint
OUT=ROOT/'results/program/804'
config=view(prior_impl.config,copies=copies)
dest=view(prior_impl.dest,OUT=OUT)
def pin(a):
    p=view(prior_impl.pin,copies=copies)(a)
    for f in [Path(__file__),Path(prior_impl.__file__)]:
        p['files'][str(f.resolve().relative_to(ROOT))]=sha(f)
    return p
action_table=view(prior_impl.action_table,ARMS=ARMS)
checked_models=view(prior_impl.checked_models,ARMS=ARMS,copies=copies)
collect=view(prior_impl.collect,action_table=action_table,checked_models=checked_models)
tests=view(prior_impl.tests,collect=collect)
checked=view(prior_impl.checked,collect=collect,dest=dest,pin=pin)
main=view(prior_impl.main,config=config,pin=pin,tests=tests,dest=dest)
if __name__=='__main__':os.umask(0o077);main(*sys.argv[1:])
