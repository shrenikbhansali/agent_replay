"""Isolate inert m&m's requests, reference graph labels, and registry. No generated code is run."""
import ast,re,json,sys
from pathlib import Path
from collections import Counter
from graph_tasks import ROOT,OUT,sha,write,read,hashid,normalize,SENSITIVE,EXCLUDE,connected
OUT=ROOT/'results'/'skills'/'mms'
OUT.mkdir(parents=True,exist_ok=True)
INFO=ROOT/'external'/'cl-code'/'skills'/'RAIVNLab--mnms.json'
REG=INFO.with_suffix('')/'mnms/constants.py'
SOURCE=ROOT/'external/cl-data/skills/mms/test_human_verified_filtered.json'
CAT=OUT/'tools.json'
PUB=OUT/'public.json'
MENU=OUT/'menus.json'
TRUTH=OUT/'answers.json'
SCOPE=OUT/'population.json'
KEYS=('human','raw')
def catalogue():
    meta=read(INFO)
    assert meta['commit']=='89037953d58b14b126ad8679b1a5ce68e4fba21f'
    import hashlib
    t=REG.read_bytes()
    assert hashlib.sha1(f'blob {len(t)}\0'.encode()+t).hexdigest()==meta['materialized']['mnms/constants.py']
    stm=ast.parse(t).body[0]
    assert isinstance(stm,ast.Assign)and stm.targets[0].id=='TOOL_METADATA'
    table=ast.literal_eval(stm.value)
    assert len(table)==33
    spec={k:dict(desc=v['description'],inputs=v['input']['modality'],outputs=v['output']['modality'])for k,v in table.items()}
    assert all(isinstance(k,str)and v['desc']and v['inputs']and v['outputs']for k,v in spec.items())
    return spec
def parse(spec,raw):
    if not isinstance(raw,list)or not all(isinstance(x,dict)and all(k in x for k in ('id','name','args'))for x in raw):return 'format'
    names=[x['name']for x in raw]
    if len(raw)<2:return 'single'
    if len(names)!=len(set(names)):return 'repeat'
    if set(names)-set(spec):return 'unknown'
    ids=[x['id']for x in raw]
    if ids!=list(range(len(raw))):return 'ids'
    edges=set()
    for i,r in enumerate(raw):
        d=json.dumps(r['args'],ensure_ascii=False)
        for val in re.findall(r'<node-(\d+)>',d):
            j=int(val)
            if j>=i:return 'order'
            e=names[j],names[i]
            if not set(spec[e[0]]['outputs'])&set(spec[e[1]]['inputs']):return 'types'
            edges.add(e)
    if len(edges)!=len(names)-1 or not connected(names,edges):return 'tree'
    return dict(names=sorted(names),edges=sorted(edges))
def prepare():
    assert sha(SOURCE)=='d74e0ef614c72c1f4b835eb6a73d983a68bb8ad01f191a297c08bb95756c7b95'
    spec=catalogue()
    q={};answers={};menus={}
    seen={k:set()for k in KEYS};drop=Counter();hist=Counter()
    for line in SOURCE.read_text().splitlines():
        r=json.loads(line)
        uid=str(r['id'])
        pair=dict(human=r['human_rewrite_request'],raw=r['user_request'])
        if not all(isinstance(v,str)and 8<=len(v)<=1200 for v in pair.values()):
            drop['format']+=1;continue
        if any(SENSITIVE.search(v)or EXCLUDE.search(v)for v in pair.values()):
            drop['topic']+=1;continue
        if any(normalize(v)in seen[k]for k,v in pair.items()):
            drop['duplicate']+=1;continue
        ref=parse(spec,ast.literal_eval(r['plan_str']))
        if isinstance(ref,str):
            drop[ref]+=1;continue
        gold=ref['names'];n=len(gold)
        assert uid not in answers and 2<=n<=3
        extras=[]
        try:alts=ast.literal_eval(r['alt_plans_str'])if r.get('alt_plans_str')else []
        except (SyntaxError,ValueError):alts=[]
        if isinstance(alts,list):
            for v in alts:
                t=parse(spec,v)
                if isinstance(t,dict)and t!=ref and t not in extras:extras.append(t)
        y=dict(**ref,group='|'.join(gold),alternate=extras)
        cand=sorted(set(spec)-set(gold),key=lambda i:hashid('distractors289|'+uid+'|'+i))[:4]
        menus[uid]=sorted(gold+cand,key=lambda i:hashid('order289|'+uid+'|'+i))
        q[uid]=dict(**pair,n=n);answers[uid]=y
        for k,v in pair.items():seen[k].add(normalize(v))
        hist[n]+=1
    assert sum(drop.values())+len(q)==882
    order=sorted(q,key=lambda u:hashid('rows289|'+u))
    def save(path,items):return write(path,{k:items[k]for k in order})
    stats=dict(n=len(q),exclusions=dict(drop),sizes=dict(hist),sets=len({x['group']for x in answers.values()}),
        alternative=sum(bool(v['alternate'])for v in answers.values()),actions=len(set(k for v in answers.values()for k in v['names'])))
    hashes={p.name:sha(p)for p in (REG,SOURCE)}
    hashes.update({CAT.name:write(CAT,spec),PUB.name:save(PUB,q),MENU.name:save(MENU,menus),TRUTH.name:save(TRUTH,answers)})
    print(stats,write(SCOPE,dict(**stats,hashes=hashes)),flush=True)
if __name__=='__main__':prepare()
