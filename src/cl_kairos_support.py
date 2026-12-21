"""Measure overlap for multi-hop and calendar questions. No model contact."""
from cl_kairos_scan import *
from cl_directory import population
from cl_world import records,D

ELIGIBLE=('member of sports team','head coach','position held','chairperson','head of government')
TERM=('2018','2022','2025')
def usable():
    banned={norm(v)for x in population().values()for v in [x['sub'],*x['value']]}
    items=[]
    for x in data():
        if x['r'] not in ELIGIBLE:continue
        if not valid(x,tuple(map(int,TERM))) or x['s']not in x['q']:continue
        vals=[x['y'][int(y)]for y in TERM]
        alln=[x['s'],*vals]
        if any(len(a)>80 or not norm(a)or '='in a or '\n'in a or '{'in a or '}'in a for a in alln):continue
        if any(norm(a) in banned for a in alln):continue
        if any(' '+norm(a)+' 'in ' '+norm(b)+' ' or ' '+norm(b)+' 'in ' '+norm(a)+' 'for a,b in combinations(alln,2)):continue
        items.append(x)
    return items
def check():
    rows=data()
    print('usable',len(usable()),Counter(x['r']for x in usable()))
    for k in (2,3):
        p=[]
        for times in combinations(range(2018,2026),k):
            sec=defaultdict(list)
            for x in rows:
                if x['r']=='head coach'and valid(x,times):sec[norm(x['s'])].append(x)
            for choice in ['fixed','changes','neutral']:
                fit=[]
                for z in rows:
                    if z['r']!='member of sports team'or times[0]not in z['y']:continue
                    if choice=='fixed'and any(z['y'].get(t)!=z['y'][times[0]]for t in times[1:]):continue
                    if choice=='changes'and not valid(z,times):continue
                    if choice=='neutral'and len(set(z['y'].values()))<2:continue
                    key=norm(z['y'][times[0]])
                    if key in sec:fit.append(key)
                p.append((choice,len(fit),len(set(fit)),times))
        for c in ['fixed','changes','neutral']:print(k,sorted((r for r in p if r[0]==c),reverse=True)[:3])
    for group in ELIGIBLE:
        v=[x for x in usable()if x['r']==group]
        sets=Counter(a for x in v for a in [norm(x['s']),*[norm(x['y'][y])for y in map(int,TERM)]])
        print(group,'no collisions',sum(all(sets[norm(x['y'][y])]==1 for y in map(int,TERM))for x in v),
          'future unique',sum(sets[norm(x['y'][2025])]==1 for x in v))
        for x in v[:2]: print(x['q'],tuple(x['y'][y]for y in map(int,TERM)))
if __name__=='__main__':check()
