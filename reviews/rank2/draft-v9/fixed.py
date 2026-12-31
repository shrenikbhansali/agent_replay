"""How much work must interpolation do beyond retaining the first leader?"""
from collections import Counter
from shared import records, curve

counts=Counter()
for tag,_,panel in records():
    t=panel['t']
    u=[curve(panel,i) for i in range(panel['j'])]
    names=panel['models']
    fixed=[round(10000*row[2]) for row in u]
    top=[i for i,v in enumerate(fixed) if v==max(fixed)]
    choice=min(top,key=lambda i:names[i])
    best2=max(range(len(u)),key=lambda i:u[i][2])
    changed=0
    for k in range(2,t+1):
        if not k&(k-1):
            continue
        best=max(range(len(u)),key=lambda i:u[i][k])
        left=2**(k.bit_length()-1)
        ends=[{i for i,r in enumerate(u) if round(10000*r[s])==max(round(10000*x[s]) for x in u)}
              for s in (left,2*left)]
        changed += best!=choice
        counts.update(n=1,tied=len(top)>1,different=best!=choice,all=best not in top,
                      unrounded=u[best][k]>u[best2][k],bracket=not bool(ends[0]&ends[1]),
                      left=best not in ends[0],right=best not in ends[1],tied_end=any(len(a)>1 for a in ends))
    if changed or len(top)>1:
        print(tag,len(top),changed)
print(counts)
assert counts['n']==515 and counts['different']==counts['all']==counts['unrounded']==79
assert counts['bracket']==7 and counts['tied']==0 and counts['tied_end']==31
