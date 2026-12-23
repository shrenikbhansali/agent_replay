"""Account for final wins gained and lost when the same weights use a different procedure."""
import sqlite3,sys,json
from pathlib import Path
import numpy as np
from trace499 import ROOT,sha,hx,put
import compare1154 as cp
import report1160 as rr

def main(tag):
    loc=ROOT/'results/program/1160'/(tag+'.json')
    proof=json.loads(loc.read_text());data=proof['runs']
    jobs={(x['arm'],x['mode'],x['support']):j for j,x in data.items() if x['m']=='o37'and x['seed']=='115401'}
    def get(a,b,c):
        j=jobs[a,b,c];folder=next(f for f in (rr.s.OUT/j,rr.g.OUT/j) if f.exists())
        assert sha(folder/'checked.json')==data[j]['check']
        x=cp.load(folder/'checked.json')
        assert sha(folder/'trace.jsonl')==x['digests']['trace.jsonl']
        return j,cp.read(folder/'trace.jsonl')
    panels={'all':None,'clean':rr.cleankeys()}
    out=dict(code=sha(Path(__file__)),reference=sha(loc),paired_analysis=sha(Path(cp.__file__)),estimates={})
    for label,keep in panels.items():
        for baseline,target in [('free','legal'),('legal','guard'),('free','guard')]:
            ids=[];rows={};stats={}
            for arm in ('memory','visible'):
                left,l=get(arm,baseline,'none');right,r=get(arm,target,'none')
                assert data[left]['adapter']==data[right]['adapter'] and data[left]['device']==data[right]['device']
                for j,x in [(left,l),(right,r)]:
                    rows[j]=x
                    ids.append(j)
                pairs=[(a,b)for a,b in zip(l,r,strict=True) if keep is None or a['key']in keep]
                z=cp.analyze(*zip(*pairs))
                starts=equal=equal_fail=0
                for a,b in pairs:
                    x=a['steps'];y=b['steps']
                    assert x[0]['before']==y[0]['before'] and x[0]['prompt']==y[0]['prompt']
                    starts+=int(x[0]['cmd']==y[0]['cmd'])
                    if [s['cmd']for s in x]==[s['cmd']for s in y]:
                        assert a['win']==b['win']
                        equal+=1;equal_fail+=int(not a['win'])
                stats[arm]=dict(first_equal=starts,all_commands_equal=equal,equal_fail=equal_fail,paired=z)
            assert len({data[j]['labels']for j in ids})==1
            keys=keep if keep is not None else {t['key']for t in rows[ids[0]]}
            change=rr.interaction(rows,ids,keys)
            key=label+'_'+target+'_minus_'+baseline
            out['estimates'][key]=dict(ids=ids,by_arm=stats,extra_recovery_on_visible_pp=change)
            print(key,change,[(s['first_equal'],s['paired']['wins'],s['paired']['gains'],s['paired']['losses'])for s in stats.values()])
    put(ROOT/'results/program/1165'/('recovery_'+tag+'.json'),out)
if __name__=='__main__':
    assert sys.argv[1].isalnum()
    main(sys.argv[1])
