"""Grade only after all entries of a declared suite are sealed. Primary and sensitivity results."""
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np,sys,json
from mms_replay import spec,suite,version,read,sha,ROOT,OUT,KEYS
from mms_cases import PUB,CAT,SCOPE,TRUTH
from swap_summary import clusters
from api_report import save
from api_bank import completed
from mms_plan import VIEWS,POLICIES,ADAPT
def load(q):
    name=version(q)
    d=completed(name)
    sealed=read(OUT/(name+'_sealed.json'))
    assert sealed['config']==vars(q)and sha(d/'done.json')==sealed['source']and d.name==sealed['run']
    vals=[]
    for view,h in sealed['views'].items():
        p=d/f'forecasts_{view}.json'
        assert sha(p)==h
        vals.extend(read(p))
    assert len(vals)==sealed['evaluated']
    return vals
def compare(row,y):
    def ok(v):return row['names']==v['names']and row['edges']==v['edges']
    x=int(ok(y))
    t=set(row['names']);z=set(y['names'])
    return dict(joint=x,names=int(t==z),alt=int(x or any(ok(v)for v in y['alternate'])),
         precision=len(t&z)/len(t),recall=len(t&z)/len(z),feasible=int(bool(row['edges'])),
         tree=int(row['names']==y['names']and row['tree']==y['edges']),cost=row['names_cost']+row['links_cost'])
def main(sizes):
    raw={}
    for m in sizes:
        for q in suite(m):raw[m,q.which,q.source]=load(q)
    # Do not access the labels until all submitted forecasts have replayed.
    info=read(SCOPE)
    assert sha(TRUTH)==info['hashes'][TRUTH.name]
    y=read(TRUTH);pub=read(PUB)
    assert list(y)==list(pub)and len(y)==info['n']==791
    g=np.array([r['group']for r in y.values()])
    n=np.array([len(r['names'])for r in y.values()]);assert set(n)=={2,3}
    assert np.array_equal(n,[x['n']for x in pub.values()])
    source=defaultdict(dict);items=[]
    for (m,kind,agent),rows in raw.items():
        for r in rows:
            uid=r['uid'];v=r['view'];arm=r['arm']
            fields=dict(model=m,wording=kind,learner=agent,view=v,arm=arm)
            score=compare(r,y[uid])
            key=m,kind,agent,v,arm
            assert uid not in source[key] and (v=='three'or len(r['names'])==pub[uid]['n'])
            source[key][uid]=score
            items.append(dict(**fields,uid=uid,group=y[uid]['group'],**score))
    assert all(list(t)==list(y)for t in source.values())
    evidence=[]
    setups=(len(POLICIES)*len(KEYS)*len(VIEWS)+4*len(ADAPT))*len(sizes)
    assert len(source)==setups
    for j,metric in enumerate(items[0].keys()):
        if metric not in ('joint','names','alt','precision','recall','feasible','tree','cost'):continue
        table={h:np.array([r[metric]for r in t.values()],float)for h,t in source.items()}
        for m in sizes:
            series={(k,agent,v,arm,'score'):z for (i,k,agent,v,arm),z in table.items()if i==m}
            def diff(kind,agent,v,arm,a,b):series[kind,agent,v,arm,'difference']=a-b
            for kind in KEYS:
                for v in VIEWS:
                    def st(arm):return table[m,kind,'static',v,arm]
                    for base in ('model','lex','mixed','code','portable','first','second','store'):
                        diff(kind,'static',v,'both_vs_'+base,st('both'),st(base))
                    diff(kind,'static',v,'memory',st('all'),st('both'))
                    diff(kind,'static',v,'code_vs_lex',st('code'),st('lex'))
            for v in VIEWS:
                z=[series[k,'static',v,'both_vs_model','difference']for k in KEYS]
                diff('human','static',v,'effect_vs_raw',*z)
            for a in ['m','h']:
                kind='human';v='full'
                for method in ('uniform','draw'):
                    agent=a+'-'+method
                    get=lambda arm:table[m,kind,agent,v,arm]
                    frozen=lambda arm:table[m,kind,'static',v,arm]
                    diff(kind,agent,v,'weights',get('model'),frozen('model'))
                    diff(kind,agent,v,'code_effect',get('both'),get('model'))
                    diff(kind,agent,v,'memory',get('all'),get('both'))
                    diff(kind,agent,v,'overall',get('both'),frozen('model'))
                    diff(kind,agent,v,'end_to_end',get('both'),frozen('first'if a=='m'else'second'))
                    if method=='draw':
                        for arm in ('model','both','all'):
                            diff(kind,agent,v,arm+'_vs_uniform',get(arm),table[m,kind,a+'-uniform',v,arm])
            names=sorted(series)
            arr=np.stack([series[h]for h in names],axis=1)
            if metric=='joint':
                groups=[]
                for tool in sorted(read(CAT)):
                    mask=np.array([tool not in t['names']for t in y.values()])
                    groups.append(arr[mask].mean(axis=0))
                lo=np.min(groups,axis=0);hi=np.max(groups,axis=0)
            for sub,mask in [('all',np.ones(len(y),bool)),('pair',n==2),('triple',n==3)]:
                if sub!='all'and metric not in ('names','joint','alt'):continue
                est=clusters(g[mask],arr[mask],seed=289)
                for idx,(k,agent,v,arm,category)in enumerate(names):
                    entry=dict(model=m,wording=k,learner=agent,view=v,arm=arm,category=category,metric=metric,subset=sub,**est[idx],
                        omit_min=lo[idx]if metric=='joint'and sub=='all'else'',omit_max=hi[idx]if metric=='joint'and sub=='all'else'')
                    evidence.append(entry)
                    if metric=='joint'and v=='full'and sub=='all'and (k=='human'or arm=='both_vs_model')and (
                       agent=='static'and arm in ['model','both','mixed','code','both_vs_model','memory','both_vs_mixed']or
                       agent!='static'and arm in ['both','both_vs_uniform','end_to_end']):
                        print(m,k,agent,arm,*[round(entry[w]*100,2)for w in ('avg','low','high','equal')],flush=True)
    save(OUT/'trial289_summary.csv',evidence);save(OUT/'trial289_cases.csv',items)
    print('validated',len(evidence),len(items),len(y),flush=True)
if __name__=='__main__':main('17')
