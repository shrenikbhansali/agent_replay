"""Separate inert public inputs from the verifier, hashing entire action sets into disjoint parts."""
from graph_tasks import AREAS,OUT,ROOT,SOURCE,sha,source,examples,defs,signature,normalize,hashid,read,write
from collections import Counter
import itertools,json
def part(area,split,what):
    assert area in AREAS and split in ('stream','dev','reserve','single')
    return OUT/f'graph276_{area}_{split}_{what}.json'
def key(*args):return hashid('|'.join(map(str,(276,*args))))
def split(area):
    tools=defs(area)
    rows,count=examples(area)
    eligible=[v for v in rows if v['types']and v['same']and v['connected']and v['e']==v['n']-1]
    files={s:sha(source(area,s))for s in ('tool_desc.json','data.json')}
    counts={};occupied=set()
    for splitname,mask in [('stream',{0,1,2}),('dev',{3}),('reserve',{4}),('single',set())]:
        rs=[r for r in eligible if (r['n']==1 if not mask else r['n']>1 and int(key('set',area,r['bare']),16)%5 in mask)]
        rs.sort(key=lambda r:key('order',area,r['uid']))
        families={v['bare']for v in rs}
        assert families.isdisjoint(occupied)
        occupied|=families
        cases={};tests={};wiring={};lens=Counter()
        for r in rs:
            u=str(r['uid'])
            assert u not in cases
            nodes=sorted(r['names'],key=lambda k:key('order-options',area,u,k))
            others=sorted(set(tools)-set(nodes),key=lambda k:key('distraction',area,u,k))
            names=sorted(nodes+others[:4],key=lambda k:key('order-options',area,u,k))
            assert [k for k in names if k in nodes]==nodes and len(names)==r['n']+4
            cases[u]=dict(q=r['q'],menu=names,n=r['n'])
            wiring[u]=nodes
            tests[u]=dict(edges=r['edges'],names=r['names'],signature=r['graph'],group=r['bare'],kind=r['kind'])
            lens[r['n']]+=1
        n=len(rs)
        counts[splitname]=dict(n=n,sets=len(families),sizes=dict(lens),probes=sum((k+4)**2*v for k,v in lens.items()),
           true_edges=sum(k*(k-1)*v for k,v in lens.items()))
        print(area,splitname,counts[splitname],flush=True)
        for what,q in [('tasks',cases),('wiring',wiring),('y',tests)]:
            p=part(area,splitname,what)
            files[p.name]=write(p,q)
    assert len(occupied)==len({v['bare']for v in eligible})
    meta=dict(area=area,tools=len(tools),dropped=dict(count),counts=counts,files=files)
    write(OUT/f'graph276_{area}_manifest.json',meta)
if __name__=='__main__':
    for area in AREAS:split(area)
