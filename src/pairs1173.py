"""Build legal crossed recommendations while preserving training strings."""
import sqlite3,collections,re,os,json,sys,functools
from pathlib import Path
import student1154 as s
from student1154 import h,hx,put,ROOT,sha
OUT=ROOT/'results/program/1173'
PLAN=ROOT/'notes/1173_pre.md'
def pins():
    return dict(s.a.pins(),**{str(p.relative_to(ROOT)):sha(p)for p in (
        s.LOCK,Path(s.__file__),Path(__file__),PLAN)})
def public(intro,hist):
    info=h.extract(intro);item=info['target']
    if info['flag']=='light' and item and any(c.startswith('take '+item+' ')and 'Nothing happens'not in x for c,x in hist):
        item=info['destination']
    tried={c[6:]for c,x in hist if c.startswith('go to ')and 'You arrive at 'in x}
    return dict(goal=info['goal'],item=item,options=[p for p in info['places']if p not in tried])
def render(item,where):return 'If still looking for '+item+', try '+where+'.'if where else 'No suggestion.'
def choice(mode,event):
    if not event['item']or not event['options']:return None
    return s.a.select(mode,event,s.table())
def cue(mode,intro,hist):
    ev=public(intro,hist)
    return render(ev['item'],choice(mode,ev))
def examples(teacher):
    proof=json.loads(s.LOCK.read_text());assert proof['pins']==s.a.pins()
    rows=s.a.read(teacher,proof['jobs'][teacher])
    assert sha(s.a.OUT/teacher/proof['jobs'][teacher]/'trace.jsonl')==proof['traces'][teacher]
    for j in proof['common']:
        r=rows[j];assert r['win'];ss=r['steps'];k=r['key']
        legal=[i for i,z in enumerate(ss)if z['cmd']in z['menu']]
        for slot in range(8):
            i=legal[(2*slot+1)*len(legal)//16];x=ss[i]
            hist=[(a['cmd'],b['obs'])for a,b in zip(ss[:i],ss[1:i+1])]
            intro=ss[0]['obs'];ev=public(intro,hist)
            dest={m:choice(m,ev)for m in s.a.MODES}
            line=s.cue(intro,hist)
            assert render(ev['item'],dest['memory'])==line
            avail=[p for p in ev['options']if 'go to '+p in x['menu']]
            matches={m:bool(v and x['cmd']=='go to '+v)for m,v in dest.items()}
            yield dict(key=k+'_'+str(slot),game=k,family=r['family'],slot=slot,index=i,cmd=x['cmd'],item=ev['item'],
                       search=bool(x['search']),matches=matches,dest=dest,avail=avail,line=line,inputs=(intro,hist,x['menu']))
def inventory(rr):
    search=[v for v in rr if v['search']]
    return dict(n=len(rr),states=len({(v['game'],v['index'])for v in rr}),search=len(search),
                first=sum(v['index']==0 for v in search),
                distinct=len({(v['game'],v['index'])for v in search}),
                hits={m:sum(v['matches'][m]for v in search)for m in s.a.MODES})
def pair(rr,strict=True):
    import networkx as nx
    groups=collections.defaultdict(list)
    for x in rr:
        if x['search']and x['matches']['memory']:groups[(x['game'],x['index'])].append(x)
    blocks=list(groups.values());g=nx.Graph()
    for i,grp in enumerate(blocks):
        a=grp[0]
        for j,other in enumerate(blocks[:i]):
            if len(grp)!=len(other):continue
            b=other[0]
            if a['game']==b['game']or(strict and a['item']!=b['item']):continue
            p=a['dest']['memory'];q=b['dest']['memory']
            if p==q or p not in b['avail']or q not in a['avail']:continue
            # Maximize changed slots first, then minimize presentation displacement.
            delta=abs(a['slot']-b['slot'])
            g.add_edge(i,j,weight=len(grp)*1000000-delta*100)
    matched=sorted(tuple(sorted(edge))for edge in nx.max_weight_matching(g))
    changes={};assign=[];original=[];swapped=[];d0=[];d1=[]
    for i,j in matched:
        a,b=blocks[i],blocks[j]
        assign.append([[v['key']for v in a],[v['key']for v in b]])
        for grp,alt in ((a,b[0]),(b,a[0])):
            for v in grp:
                where=alt['dest']['memory']
                assert v['key']not in changes and where in v['avail']and 'go to '+where!=v['cmd']
                d0.append(v['dest']['memory']);d1.append(where)
                original.append(v['line']);swapped.append(render(v['item'],where))
                changes[v['key']]=where
    assert sorted(d0)==sorted(d1)
    same=sorted(original)==sorted(swapped)
    if strict:assert same
    counts=dict(edges=g.number_of_edges(),pairs=len(matched),states=2*len(matched),slots=len(changes),
                games=len({v['game']for v in rr if v['key']in changes}),identical_hint_multiset=same,
                families=dict(collections.Counter(v['family']for v in rr if v['key']in changes)),
                positions=dict(collections.Counter(str(v['slot'])for v in rr if v['key']in changes)))
    return dict(counts=counts,allocation=assign,digest=hx(changes))
def resolve(rr,plan):
    by_key={v['key']:v for v in rr}
    changes={}
    for a,b in plan['allocation']:
        assert len(a)==len(b)
        for left,right in ((a,b),(b,a)):
            for k in left:
                where=by_key[right[0]]['dest']['memory'];v=by_key[k]
                assert k not in changes and v['search']and v['matches']['memory']and where in v['avail']
                assert v['cmd']!='go to '+where
                changes[k]=where
    assert hx(changes)==plan['digest']
    return changes
def run():
    import networkx as nx
    data={m:list(examples(m))for m in s.a.MODES}
    stock={m:inventory(v)for m,v in data.items()}
    assert all(x['n']==1776 for x in stock.values());print(stock,flush=True)
    rr=data['memory']
    sets={'strict':pair(rr)}
    if sets['strict']['counts']['states']<100:sets['destination']=pair(rr,False)
    for tag,b in sets.items():
        assert len(resolve(rr,b))==b['counts']['slots']
        print(tag,b['counts'],flush=True)
    job=os.environ['SLURM_JOB_ID']
    put(OUT/job/'checked.json',dict(job=job,networkx=nx.__version__,pins=pins(),stock=stock,pairs=sets))
if __name__=='__main__':run()
