"""Attribute architecture differences in rankings to policies, never reading new grades."""
import json,os
from pathlib import Path
from rank2.identity_data import read,SOURCES,LOCK
from rank2.identity_fit import decision
from rank2.identity_verify import proof
from rank2.decision import save
def main():
    proof()
    out={}
    for source in SOURCES:
        choices=json.loads(LOCK[source].read_text())['panels']
        for k,(a,b) in read(source).items():
            z=choices[k]
            r=decision(a,b)
            assert r['history']==z['history'] and r['future']==z['future']
            assert r['choices']==z['choices'] and r['system']==z['system']
            diff=[s for s,x in r['orders'].items() if x!=z['orders'][s]]
            equal=z['decision']==r['decision']
            print('replayed',k,diff,equal)
            out[k]=dict(mismatched_orders=diff,identical_actions=equal)
    save(Path(os.environ['RANK_PRIVATE'])/'platform.json',dict(job=os.environ['SLURM_JOB_ID'],panels=out))
if __name__=='__main__':main()
