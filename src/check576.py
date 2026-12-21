"""Exercise the 575 and 576 accounting on already-closed 533 proofs, without new outputs."""
import sqlite3,os,time
import score576 as test
from score576 import mx,ORDERS,MODELS,DRAWS,TASKS,np,base,load,sha,sheet
def run():
    tic=time.monotonic()
    for m in MODELS:
        seen=set()
        for o in ORDERS:
            keys=None
            trial=np.broadcast_to(np.full((1,15,24),.25),(16,15,24)).copy()
            trial[14]=.75
            x=test.aggregate(trial,o)
            assert abs(x['seen14'].mean()-.75)<1e-10 and abs(x['change'].mean()+.50)<1e-10
            for d in DRAWS:
                a=mx.config(m,o,d);weights,proof=mx.proof(a)
                assert set(weights)==set(proof['assignment'].values())
                prior=mx.prev.dest(m,o,d)
                loc=prior/'items.csv';assert sha(loc)==load(prior/'graded.json')['files'][loc.name]
                orig=sheet(loc)
                for v in mx.CODES:
                    z=sorted((x['id'],x['score'])for x in orig if x['stage']=='0'and x['policy']==v)
                    assert len(z)==360;seen.add(mx.hx(z))
                print('verified',m,o,d,len(weights),round(time.monotonic()-tic,1),flush=True)
        print('distinct initial matrices',m,len(seen))
if __name__=='__main__':run()
