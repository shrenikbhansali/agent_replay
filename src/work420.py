"""420. Public workflows and legacy one-submission histories. No reference files."""
from graph_tasks import OUT,ROOT,read,write,sha,defs,source
from graph_split import part
from refresh import text,keys,normalize
from functools import lru_cache
import random,numpy as np,re,collections
from types import SimpleNamespace as NS
HERE=OUT/'work420';PLAN=HERE/'plan.json'
DOM=dict(h='huggingface',m='multimedia')
VERS='DMXG'
SEEDS=(4201,4202,4203)
def parent(a):
    [p]=(ROOT/'runs').glob('order344_7_'+a+'_0_v1_*/verified.json')
    return p.parent
def deps():
    ps=[ROOT/'src'/(k+'.py')for k in ('work420','refresh','graph_tasks','graph_split','ordercheck','structcheck','solver_data')]
    ps.append(ROOT/'notes'/'420_graph_pre.md')
    for a,area in DOM.items():
        ps.extend([source(area,'tool_desc.json'),part(area,'stream','tasks'),part(area,'dev','tasks')])
        d=parent(a)
        ps.extend([d/v for v in ['complete.json','verified.json',*[f'full_plan{i}.json' for i in range(4)]]])
    return {str(p.relative_to(ROOT)):sha(p)for p in ps}
@lru_cache(maxsize=None)
def tools(a):
    d=defs(DOM[a])
    assert len(d)==dict(h=23,m=40)[a]
    assert all('->' not in k and '\n' not in k for k in d)
    return d
def valid(row,edges):
    assert isinstance(edges,(tuple,list))
    ts=tools(row['area']);menu=set(row['menu']);n=row['n']
    if len(edges)!=n-1:return False
    V=set();components={k:{k}for k in menu}
    for x,y in edges:
        if x not in menu or y not in menu or y in components[x]:return False
        if not set(ts[x]['outputs']).intersection(ts[y]['inputs']):return False
        both=components[x]|components[y]
        for t in both:components[t]=both
        V.update([x,y])
    return len(V)==n and all(components[u]==V for u in V)
def signature(edges):return '\n'.join(x+' -> '+y for x,y in sorted(edges))
def parse(row,out):
    # Each nonempty line is an edge. Only surrounding whitespace and letter case are ignored.
    lookup={k.casefold():k for k in row['menu']}
    assert len(lookup)==len(row['menu'])
    edges=[]
    for line in out.splitlines():
        if not line.strip():continue
        pair=line.split('->')
        if len(pair)!=2:return None
        edges.append(tuple(lookup.get(t.strip().casefold())for t in pair))
    return signature(edges)if valid(row,edges)else None
def select(approve,old,target,rows):
    source=list(approve);norm={u:normalize(rows[u]['q'])for u in rows}
    gram=np.round(keys(*[[text(rows[u]['q'])for u in ids]for ids in (source,target)]),12)
    def take(u,order):
        used=set();ids=[]
        for j in order:
            t=source[j];k=old[t]
            if norm[t]==norm[u]or k.issubset(rows[u]['menu'])or k in used:continue
            used.add(k);ids.append(t)
            if len(ids)==3:return ids
        raise ValueError(u)
    demos={}
    for j,u in enumerate(target):
        rank=np.argsort(-gram[j],kind='stable')
        demos[u]=dict(M=take(u,rank),X=take(u,random.Random('420|'+u).sample(range(len(source)),len(source))))
    return demos
def create():
    rows={};truth={};probe=[];dev=[];demos={};train=[];bits={}
    for a,area in DOM.items():
        x=read(part(area,'stream','tasks'));z=read(part(area,'dev','tasks'))
        assert set(x).isdisjoint(z)
        for u,r in {**x,**z}.items():
            assert len(r['menu'])==len(set(r['menu']))==r['n']+4
            rows[a+u]=dict(**r,area=a)
        d=parent(a);v=read(d/'verified.json');p=d/'complete.json'
        assert v['code']==sha(ROOT/'src'/'structcheck.py')and v['source']==sha(p)
        y=read(p);assert y['tag']=='0_v1'and y['m']=='7'and y['a']==a
        local={};log=[];old={};seen=set()
        for j,rec in enumerate(y['cases']['full']['stages']):
            p=d/f'full_plan{j}.json';assert rec['idx']==j and rec['plan']==sha(p)
            proposals=read(p);assert len(proposals)==len(rec['log'])and seen.isdisjoint(proposals)
            assert sum(rec['log'])==v['stats']['full']['phases'][j]['hits']
            seen.update(proposals)
            for (u,(nodes,edges)),bit in zip(proposals.items(),rec['log']):
                t=a+u;r=rows[t]
                E=[(r['menu'][i],r['menu'][h])for i,h in edges]
                proposal=signature(E)
                assert frozenset(k for pair in edges for k in pair)==frozenset(nodes)
                assert parse(r,proposal)==proposal and bit in (0,1)
                if j<3 and bit:
                    local[t]=proposal;old[t]=frozenset(r['menu'][i]for i in nodes)
                elif j==3:
                    log.append(t);bits[t]=[proposal,int(bit)]
        assert seen==set(x)
        development=[a+u for u in z]
        demos.update(select(local,old,list(local)+log+development,rows))
        truth.update(local);dev.extend(development);probe.extend(log)
        train.extend(local)
        print('domain',a,len(local),len(log),len(development),flush=True)
    assert (len(train),len(probe),len(dev))==(995,829,1144)
    assert len(set(train+probe+dev))==len(demos)==len(train)+len(probe)+len(dev)
    # Do not export rejected or unobserved prefix responses. The public bit log is separate from training targets.
    return dict(inputs=deps(),train=train,accepted=truth,demos=demos,probe=probe,feedback=bits,dev=dev,
                work={u:rows[u]for u in train+probe+dev})
def load():
    t=read(PLAN);assert t['inputs']==deps()
    return t
def prompt(t,u,g):
    assert g in VERS and len(g)==1
    r=t['work'][u];bank=tools(r['area']);n=r['n']
    def line(k):
        z=bank[k];doc=' '.join(z['desc'].split())[:112]
        ty=' ('+', '.join(z['inputs'])+' to '+', '.join(z['outputs'])+')'if g!='G'else''
        return k+ty+': '+doc
    start='Plan the workflow. Output only direct dependencies, one per line, written as source tool -> destination tool. Use exact names. The output of the source must feed the destination. The workflow must be connected with no cycles.\n'
    if g in ('M','X'):
        start+='Solved workflows follow. Only the final menu applies to the new request.\n'
        for i in t['demos'][u][g]:
            start+='Request: '+t['work'][i]['q']+'\nPlan:\n'+t['accepted'][i]+'\n\n'
    return (start+f'Use exactly {n} distinct tools and {n-1} dependencies.\nTool menu:\n'+'\n'.join(map(line,r['menu']))+
            '\nRequest: '+r['q']+'\nPlan:')
def train(t,v):return [[u,prompt(t,u,v),t['accepted'][u]]for u in t['train']]
def tasks(t,g):return [[u,prompt(t,u,g)]for u in t['probe']+t['dev']]
def run():
    from panelverify import tokenizer
    from schoollm import tokenize
    from sql_write import pack
    HERE.mkdir(exist_ok=True)
    t=create()
    tok=tokenizer('7')
    for v in 'DM':
        x=tokenize(tok,train(t,v))
        print('training',v,len(x),sum(len(p)for u,p,y in x),sum(len(y)for u,p,y in x),max(len(y)for u,p,y in x))
        assert all(len(y)<=160 for u,p,y in x)
    for g in VERS:
        z=pack(tasks(t,g),tok,4096-160)
        print('serving',g,len(z),sum(len(p)for u,p in z),max(len(p)for u,p in z))
    print('frozen',write(PLAN,t))
if __name__=='__main__':run()
