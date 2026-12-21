"""Aggregate which preference categories underlie the matched v2 requests."""
from cl_personas_pairs import *
s=Counter();m=Counter();topics=Counter();trans=Counter()
for k,ps in pairs():
    types={a['ptype']for p in ps for a in p}
    s.update(types)
    ts={p[0]['ptype']for p in ps if same(p)and daily(p)}
    m.update(ts)
    trans.update({(x['topic'],x['ptype'])for p in ps if same(p)and daily(p)for x in p})
for r in usable():topics[r['ptype']]+=1
out=[dict(kind=k,records=n,total_pairs_questions=s[k],daily_questions=m[k])for k,n in topics.most_common()]
save(OUT/'preference_types.csv',out)
save(OUT/'daily_joint_types.csv',[dict(topic=t,category=k,n=n)for(t,k),n in trans.items()])
print('verified categories',len(out),len(trans))

