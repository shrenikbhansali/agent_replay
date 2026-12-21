"""Recompute private choices, later observational equivalence and held-out counterfactuals."""
from cl_alias import *
from cl_delta_report import save
def check(s):
    data=ledger(s)
    a,b,c,d=[people(s,r)for r in ('learn','continue','test','dev')]
    both=a+b+c+d
    assert len(a)==len(b)==16*96 and len(c)==len(d)==16*32
    assert len(both)==len({x['j']for x in both})==len({norm(x['en'])for x in both})
    assert all(len(set(x['key']))==(4 if x['g']>=2 else 1)for x in both)
    assert all(len(set(t))==1 or len(set(t))==4 for t in zip(*(expected(s,h,'B','warm')[0]for h in HIST)))
    assert {len(set(t))for t in zip(*(expected(s,h,'B','warm')[0]for h in HIST))}=={4}
    assert all(data[k]['prior']!=data[k]['now']if data[k]['g']>=2 else data[k]['prior']==data[k]['now']for k in data)
    assert all(set(data[k]['key'][h]for k in data if data[k]['g']==g)==set(names(g))for h,g in product(HIST,range(4)))
    byid={x['j']:x for x in both}
    def rederive(row,h,k):
        text,y,j,role,view=row
        t=byid[j];menu=text.split('\nAssignments:\n')[1].split('\nRequest: ')[0]
        entries={}
        if menu!='(none)':
            entries={u:ACTIONS.index(v)for u,v in (i.split(' -> ')for i in menu.split('\n'))}
            assert len(entries)==4
        key=t['key'][h]
        if view=='other':assert entries and key not in entries
        if view=='listed':assert key in entries
        if view=='blank':assert not entries
        if view=='review':assert role=='review'
        target=t['prior']if k==WARM else t['now']
        if role=='live'and key in entries:target=entries[key]
        assert y==target and text==request(plain(t),list(entries.items()),role)
    assert np.array_equal(position(TABLE),np.arange(V))
    proof={}
    for g,part in product(('A','B'),('active','fallback')):
        rows=testset(s,g,part)
        assert len(rows)==H*(V if part=='active'else 3)
        assert all(x[1]==0 for x in rows)
        assert len(set(x[0]for x in rows))==len(rows)
        proof[g+'_'+part]=fp(rows)
        if part=='active':
            for h in HIST:
                col,y=expected(s,h,g,'other')
                for i,t in enumerate(group(s,g)):
                    sel=TABLE.T[col[i]]
                    cur=rows[i*V:(i+1)*V]
                    assert Counter(sel)=={0:27,1:27,2:27}
                    for (q,_,uid,r,v),z in zip(cur,sel):
                        assert uid==t['j']and r=='live'and v=='match'
                        assert t['key'][h]+' -> '+ACTIONS[z]+'\n' in q
    outcomes=[]
    for k in (WARM,*STAGES):
        signatures=[];sha_without_y=[];active={}
        for h in HIST:
            rows=history(s,h,k)
            assert len(rows)==(W*B if k==WARM else 2*B*T)
            for row in rows:rederive(row,h,k)
            only=rows if k==WARM else [e for i,e in enumerate(rows)if i%(B*2)<B]
            assert all(clan(byid[e[2]]['g'])=='B'for e in only)or k==WARM
            if k!=WARM:
                old=[e for i,e in enumerate(rows)if i%(B*2)>=B]
                assert Counter(old)==Counter(e for e in intake(s,h)if clan(byid[e[2]]['g'])=='A')
            signatures.append(fp(rows));sha_without_y.append(fp([(q,j,m,u)for q,y,j,m,u in rows]))
            active[h]=[(e[0],e[1])for e in only]
            if k=='blank'and h==0:common=[r[1:4]for r in rows]
            if k in ('other','consensus'):assert common==[r[1:4]for r in rows]
            if k=='consensus'and h==0:controls=rows
            if k=='vary':
                for x,x0 in zip(rows,controls):
                    if x[0]!=x0[0]:
                        assert x[2:]==x0[2:]and x[4]=='listed'
                        assert x[0].split('Assignments:')[0]==x0[0].split('Assignments:')[0]
            outcomes.append(dict(seed=s,h=h,k=k,rows=len(rows),subjects=len(set(x[2]for x in rows)),
                                 fp=signatures[-1],no_target=sha_without_y[-1],**proof))
        assert len(set(sha_without_y))==1
        assert len(set(signatures))==(4 if k==WARM else 1)
        different=sum(x!=y for x,y in zip(active[0],active[1]))
        assert (different>0)==(k==WARM)
        print(s,k,len(rows),different,signatures[0],flush=True)
    return outcomes
if __name__=='__main__':
    out=[]
    for s in SEEDS:out.extend(check(s))
    save(POOL/'proof.csv',out)
    print('verified',len(out),'histories')

