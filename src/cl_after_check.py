"""Build a prompt-only feed independently of every train outcome. Recompute with annotation readers disabled."""
from cl_after import *
from cl_cube import seq,population,eligible
from cl_catalog import parse
import gzip
def request_only(ds,s):
    groups=policy(ds,s)
    groups=[dict(group=g['group'],cohort=g['cohort'],labels=g['labels'])for g in groups]
    def rawrows(split,cohort=None):
        _,log=routes.read_file(ds,split,11)
        return [(x['uid'],x['text'],groups[x['group']],None)for x in log if not cohort or groups[x['group']]['cohort']==cohort]
    new=rawrows('test','new')
    roll(ds,s,'new','test').shuffle(new)
    old=rawrows('test','old')
    roll(ds,s,'old','test').shuffle(old)
    blocked={normal(x[1])for x in new[:1280]+rawrows('train')}
    other={normal(x[1])for x in old[:1280]}
    pool={g:[]for g in seq(ds,s)}
    for x in new[1280:]:
        g=x[2]['group'];text=normal(x[1])
        if g in pool and text not in blocked:
            pool[g].append(x)
            blocked.add(text)
    selected={g:[e for e in vs[64:] if normal(e[1])not in other][:32]for g,vs in pool.items()}
    assert all(len(v)==32 for v in selected.values())
    catalog={};items=[]
    for g in sorted(selected):
        for x in selected[g]:
            pre,service,_,_,text,role,suf=parse(prompt(x,'live',[]))
            assert text==x[1] and role=='live'
            catalog[service]=sorted(map(wording,x[2]['labels']))
            items.append(dict(service=service,text=text,uid=x[0],pre=pre,suf=suf))
    return dict(catalog=catalog,items=items)
def validate(ds,s):
    old=routes.read_gold
    try:
        routes.read_gold=lambda *a,**kw:1/0
        d=request_only(ds,s)
    finally:routes.read_gold=old
    new={x[0]:x for x in data(ds,s,'new','test')}
    p=population(ds,s)
    selected=[new[x['uid']]for x in d['items']]
    assert len({normal(x[1])for x in selected})==len(selected)==PEOPLE
    assert len(set(x[0]for x in selected))==PEOPLE
    masked={t[2]for c in COHORTS for t in probes(ds,s,c)}|{t['uid']for t in p}
    blocked={x[0]for c in COHORTS for x in data(ds,s,c,'train')}|masked
    blocked|={u for c in COHORTS for u,_ in negative(ds,s,c)}
    blockedtext={normal(x[1])for c in COHORTS for split in ('train','test') for x in data(ds,s,c,split)if x[0]in blocked}
    assert not blocked.intersection(x[0] for x in selected)
    assert not blockedtext.intersection(normal(x[1])for x in selected)
    for g,v in eligible(ds,s).items():
        candidates=[x for x in v[64:]if x[0]not in blocked and normal(x[1])not in blockedtext]
        assert candidates[:32]==[x for x in selected if x[2]['group']==g]
    index=[d['catalog'][i['service']].index(wording(x[2]['labels'][x[3]]))for x,i in zip(selected,d['items'],strict=True)]
    a=design_for(d,ds,s)
    keys=a['panels'];n=keys.shape[1]
    assert all(set(row)==set(range(len(d['catalog'][ex['service']])))for ex,row in zip(d['items'],keys.reshape(PEOPLE,-1),strict=True))
    known=np.asarray(index)
    y=np.array([default(x)for x in selected])
    synth=np.random.default_rng(s)
    z=synth.normal(size=(PEOPLE,n,1,3))*15
    signal=(known[:,None,None]==keys)[:,:,None,:] 
    val=np.einsum('nhij,ijc->nhic',signal.astype(float),np.eye(3)[DESIGN['code3']])
    assert val.shape==(PEOPLE,n,3,3)
    c={'blank':np.eye(3)[y],'panels':(z+val).reshape(-1,3)}
    picked,_=aggregate(c['panels'],d,a)
    assert np.all(picked['inverse']==known)
    mats=queries(ds,s,d,a,c)
    for name in (*GENERATED,'extra'):c[name]=synth.normal(size=(len(mats[name]),3))
    for k in AFTER:
        src={key:c[key]for key in needed(k)}
        t=lessons(ds,s,d,a,src,k,known if k=='oracle'else None)
        assert len(t)==STEPS*B
        if k=='inverse':
            ideal=t
            for text,label,uid,role,what in t:
                x=new[uid];names,values=inspect_prompt(text)[1:3]
                card=list(map(wording,x[2]['labels']))
                board=[(card.index(key),v)for key,v in zip(names,values)]
                assert act(x,role,board)==label and text==prompt(x,role,board)
                assert (default(x)!=label)==(what=='changed')
        if k=='oracle':assert t==ideal
        if k in SERVE:assert [v[0]for v in t]==[v[0]for v in ideal]
    FEED.mkdir(exist_ok=True,parents=True)
    for f,x in [('',d),('_oracle',dict(keys=index,usual=y.tolist()))]:
        file=FEED/f'{ds}_{s}{f}.json'
        if file.exists():assert load(file)==x
        else:file.write_text(json.dumps(x,ensure_ascii=False))
    assert feed(ds,s)==d
    print(ds,s,len(ideal),len(mats['panels']),len(mats['extra']),fp(d),flush=True)
if __name__=='__main__':
    for ds,s in product(DSETS,SEEDS):validate(ds,s)
    print('All checks passed')

