"""Check identity, role, support and holdouts before fitting."""
from cl_horizon import *
def verify():
    p,c=pool()
    print('population',c,fp(p),len(set(x['user']for x in p)))
    assert len({(x['client'],x['key'],x['domain'])for x in p})==len(p)
    assert all(x['before']!=x['after']for x in p)
    assert all(x['first']['old']!=x['first']['new']for x in p)
    assert len(oracle())==len(p)*6
    for s in SEEDS:
        d=partition(s)
        assert not set(x['user']for x in d['old'])&set(x['user']for x in d['new'])
        print('split',s,fp(d),[(v,len(g),len({x['user']for x in g}),sum(x['extra']is not None for x in g))for v,g in d.items()],flush=True)
        a,b,m,u=[stream(s,t)for t in ARMS]
        assert all(len(v)==2*B*T for v in [a,b,m,u])
        used=set()
        for j,x in enumerate(b):
            if j%(2*B)>=B:
                assert a[j]==m[j]==u[j]==x
            else:
                assert a[j][1:4]==m[j][1:4]==x[1:4]
                assert a[j][2:4]==u[j][2:4]
                q=p[x[2]]
                assert q['first']['new']not in x[0]
                assert q['first']['old']in x[0] and q['first']['foil']in x[0]
                assert q['client']+' | 'not in x[0]
                assert a[j][0].split('Profile updates:')[0]==x[0].split('Profile updates:')[0]==m[j][0].split('Profile updates:')[0]
            used.add(x[2])
        # Hash unique normalized prompt prefixes to keep this full-log check small.
        for name,log in zip(['blank','other','confirm'],[a,b,m]):
            contents='\n'.join(set(norm(r[0])for r in log))
            leaked=[(x['id'],v)for x in d['new']for v in ('first','extra')if x[v] and norm(x[v]['new']) in contents]
            print('raw overlap',s,name,leaked[:8],len(leaked))
            assert not leaked
        print('missing',len(p)-len(used))
        for c,mode in product(COHORTS,['first','extra']):
            views=test(s,c,mode)
            assert len({x[2]for x in views})*10==len(views)
            for j in range(0,len(views),5):
                o,l,h,k,a=views[j:j+5]
                i=o[2]
                assert l[0].replace(entry(p[i],'before'),entry(p[i]))==h[0]
                assert h[0].replace('Request: current. Answer:','Request: archive. Answer:')==a[0]
                assert h[1]!=a[1]==k[1]==l[1]==o[1]
                assert p[i]['client']+' | 'not in k[0]
            y=np.array([x[1]for x in views]).reshape(-1,2,5)
            for chk in decisions(np.eye(2)[y],y).values():assert chk['all5'].all()
            print('test',s,c,mode,len(views),fp(views),flush=True)
    print('passed all horizon checks')
if __name__=='__main__':verify()
