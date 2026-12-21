"""Disjoint public triplets for a private adaptation of KairosQA."""
from cl_kairos_support import usable,norm,records,Counter,ELIGIBLE
from cl_delta import fp,roll
from functools import lru_cache
import re
YEARS=(2018,2022,2025)
SIZES={'chairperson':32,'head of government':32,'position held':64,'head coach':64,'member of sports team':64}
def ok(v):
    return bool(2<=len(norm(v))<=74 and v==v.strip()and re.search(r'[A-Za-z]',v)
        and ('\n'not in v) and ' = 'not in v and '|'not in v and not re.fullmatch('Q[0-9]+',v))
def blocked(a,b):
    return (' '+a+' ')in(' '+b+' ')or (' '+b+' ')in(' '+a+' ')

@lru_cache(None)
def selected(limit=True):
    old={v for x in records()for v in [norm(x['label'][0]),*x['aliases'][0],*x['aliases'][1]]}
    slots=[];used=set()
    candidates=usable();roll('independent source',150).shuffle(candidates)
    for category,n in SIZES.items():
        take=0
        for x in candidates:
            if x['r']!=category:continue
            seq=[x['y'][y]for y in YEARS]
            if not all(map(ok,[x['s'],*seq])):continue
            vs=list(map(norm,[x['s'],*seq]))
            if set(vs)&old or any(blocked(k,l)for k in vs for l in used):continue
            if any(blocked(norm(v),norm(x['q']))for v in seq):continue
            used.update(vs)
            slots.append(dict(i=x['i'],question=x['q'],key=x['s'],category=category,values=seq))
            take+=1
            if limit and take>=n:break
    return slots
if __name__=='__main__':
    for limited in (False,True):
        v=selected(limited)
        print(limited,len(v),fp(v),Counter(x['category']for x in v))
        for k in SIZES:
            t=[r for r in v if r['category']==k]
            print(k,len(t),Counter(x['question'].replace(x['key'],'SUBJECT')for x in t).most_common(2))
