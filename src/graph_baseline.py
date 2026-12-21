"""Frozen graph planning. Measure the signal in tool names vs grammar and contextual scores on exact graphs."""
import numpy as np,sys,math,re,collections
from collections import defaultdict,Counter
from graph_engine import (AREAS,boards,planner,oracle_menu,route_path,scores,references,OUT,defs,objective,
                          totals)
from graph_public import AREACODES,SPLITS
from graph_split import key
from api_report import save
def feedback(pred,correct):
    return int(pred==correct)
def lexical(board,area):
    tools=defs(area)
    def words(q):
        return [k.rstrip('s')for k in re.findall('[a-z0-9]+',q.lower())if len(k)>2 and k not in
           {'the','can','your','and','for','input','output','you','this','that','use','tool','please','with','from'}]
    request=words(board.q)
    focus=set(request)
    def align(k):
        words1=set(words(k));words2=set(words(tools[k]['desc']))
        sc=len(words1&focus)/max(1,len(words1))**.5+.5*len(words2&focus)/max(1,len(words2))**.5
        m=[i for i,x in enumerate(request)if x in words1]
        if not m:m=[i for i,x in enumerate(request)if x in words2]
        idx=np.median(m)if m else len(request)/2
        return sc,idx
    n=len(board.menu)
    terms=[align(k)for k in board.menu]
    raw=np.empty((n,n))
    for i,(si,a)in enumerate(terms):
        for j,(sj,b)in enumerate(terms):
            raw[i,j]=si if i==j else (1 if b>a else 0)-abs(b-a)/max(1,len(request))
    return raw
def score_projection(board,gold,raw,full):
    y1=gold['nodes'];y2=gold['links']
    names=tuple(e[0]for e in y1)
    out={}
    n=board.n
    op=planner(board,'node')
    order=op.top(raw,4 if full else 1)
    mode=order[0]
    out.update(nodes=feedback(mode,y1),nodefrac=len(set(mode)&set(y1))/n)
    def check(z,p):
        return feedback(z,p)
    if full:out.update(nodes4=int(y1 in order))
    solvers=('plain','typed','tree','typed_tree')if full else ('typed_tree',)
    for law in solvers:
        work=planner(board,law,names)
        it=work.top(raw,4 if full and law=='typed_tree'else 1)
        assert it and work.valid(y2)
        z=it[0]
        out[law]=check(z,y2)
        if law=='typed_tree':
            out['edgefrac']=len(set(z)&set(y2))/(n-1)
            if full:
                out.update(tree4=int(y2 in it),forced=int(len(it)==1),active=int(len(it)>1))
                changes=work.exchanges(y2)
                # true graph optimal iff every exchange has nonnegative gap (ties allowed)
                gap=min([raw[i]-raw[j]for i,j in changes],default=0)
                if gap>0:assert z==y2
                if z==y2:assert gap>=-1.e-7
                out['violation']=max(0,-gap)
                out['exchanges']=len(changes)
    z=route_path(board,names,raw)
    out['path_available']=int(z is not None)
    out['path']=feedback(z if z is not None else it[0],y2)
    out['pair_first']=out['nodes']*out['typed_tree']
    out['path_first']=out['nodes']*out['path']
    # Choose first connected menu in descending order of total node score.
    result=None;count=0
    for actions in order:
        count+=1
        v=[a[0] for a in actions]
        p=planner(board,'typed_tree',v).first(raw)
        if p is not None:
            result=(actions,p)
            break
    out['connected_plan']=feedback(result,(y1,y2))
    if full:
        out.update(connected=int(result is not None),plans=count)
        assert out['connected_plan']>=out['pair_first']
    return out
def run(m,a,tag,shards):
    area=AREACODES[a]
    vals=scores(m,area,shards)
    stream=boards(area,'stream')
    train_y=references(area,'stream',stream)
    seen={tuple(b.menu[j]for j in e)for u,b in stream.items()for e in train_y[u]['links']}
    rows=[];summary=[]
    for space in SPLITS:
        bs=boards(area,space);y=references(area,space,bs)
        for u,b in bs.items():
            if (space,u)not in vals:continue
            fresh=sum(tuple(b.menu[j]for j in e)not in seen for e in y[u]['links'])
            base=dict(split=space,uid=u,n=b.n,group=y[u]['group'],kind=y[u]['kind'],new=fresh)
            neural=vals[(space,u)]
            zero=np.zeros_like(neural)
            results=score_projection(b,y[u],neural,True)
            simple=score_projection(b,y[u],lexical(b,area),True)
            baseline=score_projection(b,y[u],zero,False)
            for j,v in simple.items():results['lex_'+j]=v
            for j,v in baseline.items():results['zero_'+j]=v
            rows.append(dict(**base,**results))
    prefix='base276_'+m+'_'+a+'_'+tag
    for space in SPLITS:
        for mode,fn in [('all',lambda r:True),('free',lambda r:r['active']),('observed',lambda r:not r['new']),
                        ('novel_link',lambda r:r['new']),('n2',lambda r:r['n']==2),('n3',lambda r:r['n']==3),
                        ('n4+',lambda r:r['n']>=4),('chain',lambda r:r['kind']=='chain'),('dag',lambda r:r['kind']=='dag')]:
            arr=[r for r in rows if r['split']==space and fn(r)]
            if not arr:continue
            stats={j:np.mean([v[j]for v in arr])for j in results}
            summary.append(dict(area=area,model=m,split=space,subset=mode,cases=len(arr),
                                groups=len(set(v['group']for v in arr)),**stats))
            if mode in ('all','free'):print(m,a,space,mode,len(arr),*(f'{j}={stats[j]:.3f}'for j in
                 ['nodes','plain','typed','tree','typed_tree','path','tree4','forced','pair_first','connected_plan','lex_typed_tree','zero_typed_tree']),flush=True)
    save(OUT/(prefix+'_rows.csv'),rows)
    save(OUT/(prefix+'_summary.csv'),summary)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],sys.argv[3],list(map(int,sys.argv[4:]))or None)
