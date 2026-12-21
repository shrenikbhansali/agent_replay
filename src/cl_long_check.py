"""Check IDs, replay, calendar, roles, and teacher controls independently of model predictions."""
from cl_long import *

def check(ds,s):
    old=training(ds,s,'warm')
    ids=sequence(ds,s,'forward')
    assert ids==sequence(ds,s,'reverse')[::-1]
    known=set()
    logs={};generated={}
    for g in ids:
        rows={k:incoming(ds,s,g,k)for k in ['blank','other','mixed','sparse']}
        b,u,m,l=rows.values()
        assert len(u)==P*B
        assert sum(x[1]!=y[1] for x,y in zip(u,l))==16
        assert sum(x[1]!=y[1] for x,y in zip(u,m))==P*3
        assert all(w[1:4]==x[1:4]and x[2:4]==y[2:4]==z[2:4] for w,x,y,z in zip(b,u,m,l))
        block=set(r[2]for r in u)
        assert len(block)>P and not known.intersection(block)
        known.update(block)
        p=parse_log(ds,s,g,u)
        info,plan,req,_=p
        assert len(info['catalog'])==1
        assert len(next(iter(info['catalog'].values())))==len(policy(ds,s)[g]['labels'])
        query=cat.prompts(info,plan,'panel')
        n=len(query)//P
        r=np.random.default_rng(154)
        a=r.random((P,n,3));a/=a.sum(-1,keepdims=True)
        picks=select(ds,s,'frozen',p,a)
        assert len(req)==P
        assert all(k in info['catalog'][x['service']]for k,x in zip(picks,req))
        f=synth(ds,s,g,'frozen',u,p,picks)
        assert all(r[0].count('\nCase: review.')==int(r[3]=='review')for r in f[0])
        assert all(r[1]==u[x['i']][1] for r,x in zip(f[1][3::4],req))
        for k in ['latest','overlap','chance','repeat']:
            choice=select(ds,s,k,p,a if k=='latest'else None)
            hist=synth(ds,s,g,k,u,p,choice)
            if k=='latest':assert f==hist
            if k=='repeat':assert [v[2]for v in hist[0]]==[v[2]for v in f[0]]
        generated[g]=f[0]
        logs[g]=rows
    assert known.isdisjoint(set(x[2]for x in old))
    for direction in ORD:
        sequence0=sequence(ds,s,direction)
        for i,g in enumerate(sequence0):
            pre=sequence0[:i]
            designed={}
            for k in METHODS:
                form=k if k in logs[g]else'other'
                a=logs[g][form]
                prev=[x for j in pre for x in logs[j][form]]
                synth_prev=[x for j in pre for x in generated[j]]if k in SYN else []
                more=generated[g]if k in SYN else []
                rows,q=make_step(ds,s,direction,i,k,old,prev,synth_prev,a,more)
                assert len(rows)==P*q
                designed[k]=[rows[n:n+q] for n in range(0,len(rows),q)]
                assert [x for line in designed[k]for x in line[:B]]==a
                if q>16:
                    assert all(v[2] in {x[2]for x in old} for line in designed[k][:2]for v in line[B:B+8])
            for j in range(P):
                t=designed['other'][j]
                assert all(w[1:4]==x[1:4]for w,x in zip(t,designed['blank'][j]))
                assert t==designed['latest'][j][:32]==designed['frozen'][j][:32]
                assert t[:30]==designed['keepfrozen'][j][:30]==designed['keeplatest'][j][:30]
                assert t[:24]==designed['onlyA'][j][:24]
    print(ds,s,ids,'requests',len(known),'verified',flush=True)
if __name__=='__main__':
    for ds,s in product(DSETS,SEEDS):check(ds,s)
    print('passed')

