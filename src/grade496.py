"""The only interface that joins a training dialogue reference program to a committed reply."""
from anchor496 import ROOT,OUT,DOC,sha,read,write,Path,os,sys,locked,public,Counter
from catalog495 import source,SETS
from project495 import GUARD,ids,visible
from schoolscore import execute
from querystats import dump,csvfile
from contextbank import records
from refresh import normalize
from collections import defaultdict
import re,numpy as np
SECRET=OUT/'private';REF=SECRET/'targets.json'
def sources():
    return {p.name:sha(p)for p in [Path(__file__),DOC,GUARD,OUT/'seal.json']+[
        ROOT/'src'/(s+'.py')for s in ('schoolscore','draftexec','schema_load','querystats','catalog495','project495')]}
def view(cases):
    v=public();by={}
    for group,rec in cases.items():
        for u in rec['ids']:
            assert u not in by
            by[u]=dict(db=rec['db'])
    return dict(table=v['table'],work=by,dev=list(by))
def target(o,y):
    if not o:return 0
    return int(y is not None and y[o[0]]==o[1])
def oracle(cases):
    v=visible();assert sha(GUARD)==v['private']
    g=read(GUARD)['roles'];target_sql={};details={};by=defaultdict(list)
    for u,r in cases.items():
        assert r['messages']==v['turns'][u]['messages']
        by[r['corpus']].append(u)
    for k,subset in by.items():
        assert k in SETS
        z=source(k)
        for group in subset:
            x=g[group];i=x['i']
            assert x['source']==k and ids(k,i)==group
            d=cases[group];r=z[i];t=r['interaction']
            assert [w['utterance']for w in t]==d['messages']and d['db']==r['database_id']
            for u,item in zip(d['ids'],t):
                sql=item['query'];target_sql[u]=sql
                details[u]=dict(ordered=int(bool(re.search(r'\border\s+by\b',sql,re.I))),goal_copy=x['final_in_practice'])
    return target_sql,details
def rows(cases):
    return [(k,j,u)for k,z in cases.items()for j,u in enumerate(z['ids'])]
def score(z,d,answers):
    assert set(answers)==set(d)
    truth=read(REF)
    assert truth['files']==sources()
    return {u:target(truth['targets'][u],answers[u])for u in d}
def run():
    z,x=locked();cases=z['cases']
    assert not (OUT/'graded.json').exists()
    q,meta=oracle(cases);assert set(q)==set(x)
    answers,n=execute(view(cases),dict(gold=q,agent={u:t['sql']for u,t in x.items()}))
    prev=public()['work'];training=set((prev[u]['db'],normalize(prev[u]['q']))for u,a,b in records('D'))
    targets={};outcomes={};details=[];side=[];sig=defaultdict(set)
    for k,j,u in rows(cases):
        a=cases[k];record=answers[u]
        (st,y),(obs,v)=record['gold'],record['agent']
        order=1-meta[u]['ordered'];goal=None if y is None else [order,y[order]]
        targets[u]=goal;ok=outcomes[u]=target(goal,v)
        msg=a['messages'][j];domain=a['db']
        details.append(dict(uid=u,corpus=a['corpus'],db=domain,group=k,prior=a['prior'],position=j+1,
            turns=len(a['ids']),clarified=int('|'in msg),repeat=int((domain,normalize(msg))in training),
            **meta[u],reference=st[0],status=obs[0],empty=int(y is not None and st[2]==0),
            valid=int(v is not None),scored=int(y is not None),reward=ok,inp=x[u]['inp'],out=x[u]['out']))
        if j:sig[a['corpus'],domain,msg].add(u)
    for k,a in cases.items():
        scores=[outcomes[u]for u in a['ids']]
        side.append(dict(group=k,corpus=a['corpus'],db=a['db'],prior=a['prior'],n=len(scores),
                  all_success=min(scores),mean=sum(scores)/len(scores),first=scores[0]))
    identical=[]
    for c in SETS:
        for zone in ['all','follow','first','scorable','follow_scorable','no_goal_overlap','prior_dev']:
            def keep(v):
                if zone=='all':return True
                if zone=='follow':return v['position']>1
                if zone=='first':return v['position']==1
                if zone=='scorable':return v['scored']
                if zone=='follow_scorable':return v['position']>1 and v['scored']
                if zone=='no_goal_overlap':return v['position']>1 and not v['goal_copy']
                if zone=='prior_dev':return v['position']>1 and v['prior']=='dev'
            ix=np.array([bool(v['corpus']==c and keep(v))for v in details])
            if ix.any():
                a=dump(OUT,c+'_'+zone,np.array([v['db']for v in details]),ix,
                  {f:np.array([v[f]for v in details],float)for f in ('reward','valid','scored','empty','repeat','goal_copy','clarified','inp','out')})
                if zone in ('all','follow','first'):print(c,zone,int(ix.sum()),a['reward']['mean'],a['scored']['mean'],flush=True)
        dump(OUT,c+'_dialogues',np.array([v['db']for v in side]),np.array([v['corpus']==c for v in side]),
             {f:np.array([v[f]for v in side],float)for f in ('all_success','mean','first')})
        grouped=[us for (corp,db,m),us in sig.items()if corp==c and len(us)>1]
        with_valid=[us for us in grouped if all(targets[u]is not None for u in us)]
        conflict=[us for us in with_valid if len({tuple(targets[u])for u in us})>1]
        identical.append(dict(corpus=c,groups=len(grouped),instances=sum(map(len,grouped)),valid_groups=len(with_valid),
                      different_signature=len(conflict),different_instances=sum(map(len,conflict))))
    csvfile(OUT/'same_wording.csv',identical);csvfile(SECRET/'turns.csv',details);csvfile(SECRET/'dialogs.csv',side)
    write(REF,dict(files=sources(),targets=targets))
    write(OUT/'verdicts.json',dict(seal=sha(OUT/'seal.json'),results=outcomes))
    print(write(OUT/'graded.json',dict(source=sources(),executions=n,
        files={str(p.relative_to(OUT)):sha(p)for p in [REF,OUT/'verdicts.json',*sorted(OUT.rglob('*.csv'))]})))
if __name__=='__main__':
    os.umask(0o077);SECRET.mkdir(parents=True,exist_ok=True);run()
