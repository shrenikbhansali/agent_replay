"""Reference A. Decision about one subject using ordinary Python on chronological histories."""
from collections import Counter
def qualifies(d,i,s,x):
    assert s in (0,1)
    H=sorted(x.history,key=lambda e:e.day)
    a=[e for e in H if e.cat==d.tag];b=[e for e in H if e.cat==d.mark]
    ok=[e for e in H if e.verified];bad=[e for e in H if not e.verified]
    values=[e.value for e in H]
    sites=Counter(e.site for e in H)
    n=len(H)
    def ans():
        match i:
            case 0:return n>2 if s else n>=2
            case 1:return ok if s else H and not bad
            case 2:return len(a)<=1 if s else len(a)==1
            case 3:return H and (min(values)>d.T if s else min(values)>=d.T)
            case 4:return a or b if s else a and b
            case 5:return len(H)>len(a) if s else not a
            case 6:return any(e.value>=d.T for e in bad) if s else not any(e.value>=d.T for e in ok)
            case 7:return (H and not ok) if s else bad
            case 8:return not ok if s else not H
            case 9:return H and (max(values)if s else min(values))>=x.target
            case 10:return H and (H[0].day<=d.day if s else H[0].day<d.day)
            case 11:return ok and (ok[0].day<d.day if s else ok[-1].day>d.day)
            case 12:return H and H[-1 if s else 0].verified
            case 13:return a and b and (a[-1].day<b[0].day if s else a[0].day<b[-1].day)
            case 14:return any(e.verified for e in a) if s else (a and a[0].verified)
            case 15:return H and sum(values)>=(d.T if s else d.T*n)
            case 16:return (len(a) if s else len({e.site for e in a}))>=2
            case 17:return any((v==2 if s else v>=2) for v in sites.values())
            case 18:return sum(e.value for e in (bad if s else ok))>=d.T
            case 19:return len(ok)>len(bad) if s else len(ok)>=2
            case 20:return (ok and any(y>=d.T for y in values)) if s else any(e.value>=d.T for e in ok)
            case 21:return any(y==(d.T if s else x.target)for y in values)
            case 22:return any((z.site!=w.site if s else z.site==w.site)for z in a for w in b)
            case 23:return any((y.cat!=d.tag if s else y.cat==d.tag)for y in ok if y.day>d.day)
            case 24:return len(set(values))>1 if s else len(set(values))<n
            case 25:return (not x.exempt and ok)if s else x.exempt or ok
            case 26:return all(e.cat==(d.mark if s else d.tag)for e in bad)
            case 27:return all(e.value>=d.T for e in ok) if s else all(e.value<d.T for e in bad)
            case 28:return len(ok)>=(1+x.exempt if s else 2-x.exempt)
            case 29:return any(y>=x.target+(2 if s else -2)*x.exempt for y in values)
            case _:raise ValueError(i)
    return bool(ans())
