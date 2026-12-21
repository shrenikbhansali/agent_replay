"""Inert TaskBench text and topology. No tool is ever executed. Prepare an eligible sample before modeling."""
from solver_data import ROOT,hashid,read,sha,write,SENSITIVE
import re,json,sys,itertools
from collections import Counter,defaultdict
SOURCE=ROOT/'external'/'cl-data'/'skills'/'taskbench'
OUT=ROOT/'results'/'skills'/'graphs'
OUT.mkdir(exist_ok=True,parents=True)
EXCLUDE=re.compile(r'(?i)\b(?:adult|abuse\w*|abduct\w*|traged\w*|attack\w*|combat\w*|firearm\w*|weapon\w*|hospital|clinical|patient\w*|medical\w*|lawyer\w*|pharma\w*|genome\w*|dna|tissue\w*|cellular|protein\w*|cancer\w*|suicid\w*|murder\w*|gun\w*|war\w*|blood\w*|battles?|terror\w*|sexual\w*|nudi\w*|porn\w*|cocaine|injur\w*|kill\w*|missile\w*|soldier\w*|military|drones?|malware\w*|security|cyber\w*|vulnerab\w*|ssh|bash|linux|login|secret|script\w*|executabl\w*|subprocess|password|username|virus\w*|exploit\w*|nuclear|investment\w*|crypt\w*|email\w*|stock\w*|profane|loans?|ssn|sensitive)\b|https?://|@|\x00|<\|')
AREAS=['multimedia','huggingface']
def source(area,name):
    assert area in AREAS
    return SOURCE/f'data_{area}'/name
def defs(area):
    x=read(source(area,'tool_desc.json'))['nodes']
    return {t['id']:dict(desc=t['desc'],inputs=t['input-type'],outputs=t['output-type'])for t in x}
def normalize(q):return ' '.join(re.findall('[a-z0-9]+',q.lower()))
def signature(ns,links):return ','.join(sorted(ns))+'|'+';'.join('>'.join(pair)for pair in sorted(links))
def acyclic(names,edges):
    rest=set(names)
    while rest:
        choices=rest-{y for x,y in edges if x in rest}
        if not choices:return False
        rest-=choices
    return True
def connected(names,edges):
    seen={names[0]}
    for _ in names:
        seen|=set(itertools.chain.from_iterable(e for e in edges if set(e)&seen))
    return seen==set(names)
def map_row(row,tools):
    q=row['user_request']
    if not isinstance(q,str)or not 10<=len(q)<=1200:return 'length'
    if SENSITIVE.search(q)or EXCLUDE.search(q):return 'topic'
    nodes=row['task_nodes'];links=row['task_links']
    ns=[v['task']for v in nodes]
    if not ns or len(ns)>12 or len(ns)!=len(set(ns)):return 'nodecount'
    if not set(ns)<=set(tools):return 'outside'
    edges=[(r['source'],r['target'])for r in links]
    if len(set(edges))!=len(edges)or any(a not in ns or b not in ns for a,b in edges):return 'badedge'
    if not acyclic(ns,edges):return 'cycle'
    if len(ns)!=row['n_tools']:return 'sizechanged'
    compatible=all(set(tools[u]['outputs'])&set(tools[v]['inputs'])for u,v in edges)
    seen=set()
    for j,v in enumerate(nodes):
        for k in re.findall(r'<node-(\d+)>',json.dumps(v.get('arguments',[]))):
            if int(k)>=len(ns):return 'badref'
            seen.add((ns[int(k)],ns[j]))
    graph=signature(ns,edges)
    bare=','.join(sorted(ns))
    return dict(uid=row['id'],q=q,names=sorted(ns),edges=sorted(edges),n=len(ns),e=len(edges),graph=graph,bare=bare,
        same=seen==set(edges),connected=connected(ns,edges),types=compatible,kind=row['type'])
def examples(area):
    count=Counter();seen=set();rows=[];tools=defs(area)
    with source(area,'data.json').open()as f:
        for s in f:
            if not s.strip():continue
            t=map_row(json.loads(s),tools)
            if isinstance(t,str):count[t]+=1;continue
            q=normalize(t['q'])
            if q in seen:count['duplicate']+=1;continue
            seen.add(q);rows.append(t)
    assert len(set(v['uid']for v in rows))==len(rows)
    return rows,count
def survey():
    for area in AREAS:
        rows,count=examples(area)
        print('survey',area,len(rows),count,flush=True)
        for group,rs in [('all',rows),('strict',[r for r in rows if r['types']and r['same']and r['connected']])]:
            keys=Counter(r['graph']for r in rs)
            features={k:sum(bool(r[k])for r in rs)for k in ('types','same','connected')}
            print(group,len(rs),features,'shapes',Counter(r['kind']for r in rs),'tasks',Counter(r['n']for r in rs))
            print('graphs',len(keys),'sets',len({r['bare']for r in rs}),'repeat',sum(k>1 for k in keys.values()),
                 'nodes',len(set(k for r in rs for k in r['names'])),'edges',len(set(k for r in rs for k in r['edges'])),
                 'first',keys.most_common(1))
        shape=Counter((r['n'],r['e'])for r in rows if r['types']and r['same']and r['connected'])
        print(shape.most_common(14))
if __name__=='__main__':survey()
