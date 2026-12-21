"""Preflight only. Exclude the 1,024 deployment and 256 label-free calibration IDs for this split."""
from cl_calendar import *
def normal(text):return ' '.join(text.casefold().split())
def eligible(ds,s):
    cohort=data(ds,s,'new','test')
    roll(ds,s,'new','test').shuffle(cohort)
    known={normal(x[1])for x in cohort[:1280]}
    known.update(normal(x[1])for c in COHORTS for x in data(ds,s,c,'train'))
    pool={j:[]for j in seq(ds,s)}
    for x in cohort[1280:]:
        if normal(x[1])in known or x[2]['group']not in pool:continue
        known.add(normal(x[1]))
        pool[x[2]['group']].append(x)
    return pool
if __name__=='__main__':
    for ds,s in product(DSETS,SEEDS):
        g=eligible(ds,s)
        print(ds,s,{k:len(v) for k,v in g.items()},sum(map(len,g.values())))
