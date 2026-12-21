"""Cross-check the language suite before looking at model outputs."""
import agent_signals
from world465 import *
from language465 import instruction
from sql465 import statement
from sql_guard import run_sql,stored_objects,bounded
from draftexec import finger
from collections import Counter
import sys,collections
def files():
    return [PLAN,Path(__file__),*[ROOT/'src'/(n+'.py')for n in ('language465','world465','sql465','oracle465','drafts','sql_guard','draftexec')]]
def sig():
    return {p.name:sha(p)for p in files()}
def inspect(d):
    codes={(i,s):statement(d,i,s)for i in range(30) for s in range(2)}
    store={z:[]for z in codes}
    worlds=[]
    for n in range(WORLDS):
        rows=world(d,n)
        worlds.append(h(json.dumps(rows)))
        db=bounded(make_db(d,rows))
        for (i,s),q in codes.items():
            y=answer(d,i,s,rows)
            ok,tabs,r=run_sql(db,q)
            assert ok=='ok' and sorted(r)==[(k,)for k in y],(d.entity,i,s,n,ok,y,r,q)
            store[i,s].append(finger(r)[1])
        db.close();stored_objects.cache_clear()
    stats=[]
    for i in range(30):
        a,b=[store[i,s]for s in range(2)]
        both=[k for k in range(WORLDS)if a[k]==b[k]]
        diff=[k for k in range(WORLDS)if a[k]!=b[k]]
        assert diff,(d,i)
        for s in (0,1):
            assert len(set(store[i,s]))>1
        stats.append(dict(family=index(d,i),db=d.entity,op=i,axis=taxonomy(i),agree=len(both),witness=diff[0],first=int(diff[0]==0)))
    return codes,store,stats,worlds
def validate():
    stats=[];public={};ref={};examples={};seen={}
    for d in EVAL+SUPPORT:
        codes,store,values,w=inspect(d)
        groups=Counter(tuple(v)for v in store.values())
        assert len(groups)==60,(d.entity,len(groups))
        print(d.entity,'n worlds',len(w),'patterns',len(groups),'first disagreement',sum(z['first']for z in values),
             'same somewhere',sum(z['agree']>0 for z in values),flush=True)
        for z in values:
            i=z['op'];f=z['family'];s=orientation(d,i)
            for pos,(k,alt) in enumerate([(s,0),(s,1),(1-s,0)]):
                u=h(f+'|'+str(pos))
                q=instruction(d,i,k,alt)
                assert q.endswith('.') and '{' not in q and '}' not in q
                r=dict(db=d.entity,q=q,prompt=base(d,q))
                if d in EVAL:
                    public[u]=r
                    assert q not in seen,(q,u,seen.get(q))
                    seen[q]=u
                    ref[u]=dict(**z,side=k,pos=pos,truth=store[i,k],foil=store[i,1-k],sql=codes[i,k],
                       alternative=codes[i,1-k],equivalents=groups[tuple(store[i,k])],worlds=w)
                else:examples[u]=dict(**r,**{j:v for j,v in z.items()if j!='db'},pos=pos,side=k,sql=codes[i,k])
        if d in EVAL:stats+=values
    assert len(stats)==120 and len(public)==len(ref)==360 and len(examples)==720
    print('checks',len(stats),sum(z['agree']for z in stats),sum(z['first']for z in stats),len(seen))
    print('selected50',h(json.dumps(sorted(z['family']for z in stats)[:50])))
    return public,ref,examples,stats
def run(release=False):
    os.umask(0o077)
    pub,refs,a,s=validate()
    pilot=sorted(t['family']for t in s)[:50]
    pack=OUT/'pilot_v2.json'
    data={u:dict(**x,**{k:refs[u][k]for k in ('op','side','pos','family','witness','sql','alternative')})
        for u,x in pub.items()if refs[u]['family']in pilot}
    assert len(data)==150
    if not release:
        print('pack',write(pack,dict(files=sig(),tasks=data)))
        return
    authored=read(pack)
    assert authored['files']==sig()and authored['tasks']==data
    print('released',write(PUB,dict(files=sig(),tasks=pub)),
         write(REF,dict(files=sig(),public=sha(PUB),stats=s,answers=refs)),
         write(OUT/'support.json',dict(files=sig(),examples=a)))
if __name__=='__main__':run('release'in sys.argv)
