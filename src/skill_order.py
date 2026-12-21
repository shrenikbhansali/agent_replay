from skill_rooms import *
from skill_search import visible
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
def run(pair):
    i,d=pair
    results=[]
    for trial in (0,1):
        random.seed(i+5432+trial)
        s=Play()
        pp=list_places(s.load(d))
        if trial:random.shuffle(pp)
        obs={}
        for k in pp:
            x=s.step('go to '+k)
            if x=='Nothing happens.':x=s.step('examine '+k)
            if 'closed' in x.lower():x=s.step('open '+k)
            assert k in x.lower()
            obs[k]=visible(x)
        results.append((len(s.log),obs))
    assert results[0][1]==results[1][1],(i,results)
    return dict(index=i,obs=len(results[0][1]),moves1=results[0][0],moves2=results[1][0])
if __name__=='__main__':
    cases=[(i,d)for i,(p,d)in enumerate(islice(games(),104))]
    with ProcessPoolExecutor(4)as w:
        rows=[]
        for r in w.map(run,cases):
            rows.append(r)
            if len(rows)%10==0:print(len(rows),'complete')
    (DST/'order.json').write_text(json.dumps(rows,indent=1)+'\n')
    print(len(rows),sum(r['obs']for r in rows),sum(r['moves1']!=r['moves2']for r in rows))
