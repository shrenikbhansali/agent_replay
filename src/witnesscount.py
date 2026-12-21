"""Observation-only summary of equivalent scripts after a single approval."""
from querystats import rows,raw
from collections import Counter
import re,sys
def report(m,w):
    v,x,o=raw(m,w)
    log=rows(m,w,('main',))['B']
    count=Counter()
    how=Counter()
    for u,j,y in zip(v['stream'],log['stream'],log['bits']):
        if not y:continue
        groups=o[u]['group'];a=v['work'][u]['actions']
        s=[x[k]['sql']for k in a]
        assert j>=0 and s[j]is not None
        pos={s[i]for i,r in enumerate(groups[0])if r==groups[0][j]}
        neg={s[i]for i,r in enumerate(groups[1])if r>=0 and r!=groups[1][j]}
        assert None not in pos|neg and pos.isdisjoint(neg)
        def norm(t):return re.sub(r'[\s;]','',t.lower())
        count.update(all=1,equivalent=len(pos)>1,distinct=len(set(map(norm,pos)))>1,more=len(pos)>2,
            can_shorten=any(len(z)<len(s[j])for z in pos),alternatives=len(pos)-1,contrasts=len(pos)*len(neg),
            bad=len(neg)>0,empty=o[u]['meta'][j][2]==0)
        how[j]+=1
    print(m,w,dict(count),dict(how),flush=True)
if __name__=='__main__':
    for m in '17':
        for w in (4,6):report(m,w)
