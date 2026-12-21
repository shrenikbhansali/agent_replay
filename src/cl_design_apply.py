"""Realized replay risks for each name and each incorrect source, including older archives."""
from cl_consolidate import *
from cl_delta_report import save,grouped,DEST

def run():
    rows=[];counts=[];bags=[]
    for s in SEEDS:
        db=records()
        lookup={subject_q(x):x for x in db.values()}
        owner={x['values'][1]:x for x in db.values()}
        reference=stream(s,'literal')
        for k in ('literal','swap','order','fixed','corpus','few','rollback'):
            values=defaultdict(list);u=Counter()
            for ix,(p,y) in enumerate(stream(s,k)):
                q,m,b,w=parse(p)
                if not b or m!='current':continue
                # Identify matched sheets via a past *visible* assignment in the literal condition.
                ref,cy=reference[ix];rq,rm,rb,rw=parse(ref)
                if cy not in {v for _,_,v in rb}:continue
                assert (q,m,w)==(rq,rm,rw)
                z=lookup[q]
                d=dict((a,v)for _,a,v in b)
                active=d[z['key']]
                o,c,e=z['values']
                assert c==cy and len(set(d.values()))==4
                assert (active!=y)==(k=='fixed')
                values[z['i']].append(active)
                u['present']+=1
                u['policy_bad']+=int(active!=y)
                u['default']+=int(active==c)
                u['archive']+=int(active==o)
                u['places']+=sum(v==active for a,v in d.items()if a!=z['key'])
                original_values={v for _,_,v in rb}
                if k in ('literal','swap','order','fixed','few'):
                    assert original_values==set(d.values())
                if k in ('swap','order'):
                    bags.append((k,len(original_values)))
            assert u['present']==4096 and u['places']==0
            for i,v in values.items():
                assert len(v)==16
                x=db[i];o,c,e=x['values']
                # These empirical rates condition on the question across its random panels.
                # An address depending on the whole panel could take advantage of other correlations.
                rows.append(dict(seed=s,arm=k,i=i,distinct=len(set(v)),default_sep=1-v.count(c)/len(v),
                                 archive_sep=1-v.count(o)/len(v),constant_sep=1-max(Counter(v).values())/len(v)))
            counts.append(dict(seed=s,arm=k,**u))
    save(DEST/'design'/'observed.csv',rows)
    save(DEST/'design'/'comparisons.csv',counts)
    summary=list(grouped(rows,['arm'],['distinct','default_sep','archive_sep','constant_sep'],True))
    save(DEST/'design'/'observed_means.csv',summary)
    for x in summary:print(x['arm'],*[round(x[q],5)for q in ('distinct','distinct_min','distinct_max','default_sep','archive_sep','constant_sep')])
    print('checked',len(rows),Counter(bags))
if __name__=='__main__':run()
