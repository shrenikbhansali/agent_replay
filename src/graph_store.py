"""Produce immutable memories from one-bit whole-graph verification. No answers are passed to planning."""
import numpy as np,sys
from graph_engine import AREAS,planner,route_path,boards,references,objective,scores
from graph_tasks import ROOT,OUT,read,write,sha,hashid
from graph_public import AREACODES
from graph_baseline import lexical
from graph_split import part
from collections import Counter
from api_report import save
METHODS=('raw','lex','both')
def canonical(actions):
    return tuple(sorted(actions))
def tx(options):
    return [[int(i),int(j)]for i,j in options]
def centers(raw):
    eye=np.eye(len(raw),dtype=bool)
    out=np.zeros_like(raw,dtype=np.float64)
    for mask in (eye,~eye):
        z=raw[mask]
        out[mask]=(z-z.mean())/max(1.e-5,z.std())
    return out
def mixed(raw,lex):
    return .5*(centers(raw)+centers(lex))
def alternatives(b,raw,attempts=4):
    for z in planner(b,'node').top(raw,attempts):
        selected=[i for i,j in z]
        p=route_path(b,selected,raw)
        tree=planner(b,'typed_tree',selected).first(raw)
        if p is not None:
            assert tree is not None
            yield z,p,'path'
        if tree is not None and p!=tree:yield z,tree,'tree'
def collect(b,raw,submit):
    attempts=[]
    for z,links,law in alternatives(b,raw):
        assert len(z)==b.n and len(links)==b.n-1
        assert planner(b,'typed_tree',[i for i,_ in z]).valid(links)
        bit=submit(z,links)
        attempts.append(dict(law=law,nodes=tx(z),links=tx(links),passed=bit))
        if bit:break
    # Never hand a reference to the agent.
    return attempts
def verify_only(y):
    def check(nodes,links):
        return int(nodes==y['nodes'] and links==y['links'])
    return check
def take(board,vals):
    return dict(raw=vals,lex=board,both=mixed(vals,board))
def logfile(m,a,src):return OUT/f'approvals278_{m}_{a}_{src}.json'
def store(m,a):
    x=AREACODES[a]
    stream=boards(x,'stream')
    y=references(x,'stream',stream)
    f=scores(m,x)
    assert len(stream)==len([u for k,u in f if k=='stream'])
    records={method:{}for method in METHODS}
    for u,b in stream.items():
        lex=lexical(b,x)
        for src,raw in take(lex,f[('stream',u)]).items():
            records[src][u]=collect(b,raw,verify_only(y[u]))
    for src,run in records.items():
        good={u:r[-1]for u,r in run.items()if r and r[-1]['passed']}
        stats=dict(cases=len(run),attempts=sum(len(r)for r in run.values()),first=sum(r[0]['passed']for r in run.values()if r),
           passed=len(good),empty=sum(not r for r in run.values()),tree=sum(v['law']=='tree'for v in good.values()))
        assert all(len(r)<=8 and len({str([z['nodes'],z['links']])for z in r})==len(r) and
                   not any(t['passed']for t in r[:-1])for r in run.values())
        path=OUT/f'trials278_{m}_{a}_{src}.json'
        record=write(path,dict(stats=stats,runs=run))
        ids=write(logfile(m,a,src),dict(tasks=sha(part(x,'stream','tasks')),status=stats,plans=good,source=record))
        print(m,a,src,stats,ids[:10],flush=True)
def recover(m,a,src):
    rec=read(logfile(m,a,src))
    assert rec['tasks']==sha(part(AREACODES[a],'stream','tasks'))
    return {u:{k:tuple(tuple(e)for e in p[k])for k in ('nodes','links')}for u,p in rec['plans'].items()if p['passed']==1}
def replay(m,a):
    # A second reconstruction in a separate job avoids feeding the log into a collector.
    area=AREACODES[a]
    f=scores(m,area);boards0=boards(area,'stream')
    ans=references(area,'stream',boards0)
    for src in METHODS:
        p=OUT/f'trials278_{m}_{a}_{src}.json'
        good=recover(m,a,src);raw=read(p)
        assert read(logfile(m,a,src))['source']==sha(p)
        assert list(raw['runs'])==list(boards0)
        for u,b in boards0.items():
            fwd=take(lexical(b,area),f['stream',u])[src]
            run=collect(b,fwd,verify_only(ans[u]))
            assert raw['runs'][u]==run
            assert (u in good)==bool(run and run[-1]['passed'])
            if u in good:
                assert all(good[u][k]==ans[u][k]for k in ['nodes','links'])
        print('verified',a,m,src,len(good),flush=True)
if __name__=='__main__':
    (replay if sys.argv[1]=='test'else store)(*sys.argv[2:4])
