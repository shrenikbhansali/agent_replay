"""Define the 12 controlled learning boundaries. No access to future feedback."""
import agent_signals
from board462 import ROOT,sha,read,write
from catalog470 import features,CUES
from refresh import public,BANK,TASKS,get,text,keys,normalize,multiple
from align468 import code,OPS
from pathlib import Path
from collections import Counter
import hashlib,json,os,re,itertools,sys,numpy as np
OUT=ROOT/'results/program/470'
DOC=OUT/'inputs.json'
SEEDS=(4701,4702)
TYPES=('ge','distinct','group','high','avg','count','order','gt','lt','sum','neg','low')
WRITES='NFR'
def h(u):return hashlib.sha256(('470|'+u).encode()).hexdigest()
def files():
    return [BANK,TASKS,Path(__file__),ROOT/'notes/470_pre.md']+[ROOT/'src'/(n+'.py')for n in ('catalog470','refresh','school','align468','sql_write')]
def load():
    d=read(DOC)
    assert d['sources']=={p.name:sha(p)for p in files()}
    return d
def operation(y):
    w,t=code(y)
    ops={s for s,v in zip(OPS,t)if v}
    ops-={'nested'}
    ops.update(re.findall(r'>=|<=|(?<![<>])>(?!=)|(?<![<>])<(?!=|>)',y or ''))
    return ops
STOP=set('a an all how for and of by the in as is have are has to from what which who or on me show list tell give with get name names include that find any there please their whose return each s'.split())
def phrases(q):
    w=normalize(q).split()
    return {' '.join(w[j:j+i])for i in (1,2)for j in range(len(w)-i+1) if all(y.isalpha()and len(y)<=16 for y in w[j:j+i]) and any(y not in STOP for y in w[j:j+i])}
def compile_rules(active,base):
    if not active:return []
    ph=[phrases(q)for q,y in active]
    acts=[operation(y)for q,y in active]
    rules=[]
    for term in sorted(set.union(*ph)):
        j=[z for z,v in enumerate(ph)if term in v]
        if len(j)<4:continue
        hits=Counter(x for i in j for x in acts[i])
        for op,n in sorted(hits.items()):
            prior=base.get(op,0.)
            post=(n+2*prior)/(len(j)+2.)
            if n>=4 and post>=.65 and post-prior>=.22:
                quality=(post-prior)*np.sqrt(len(j))*(1+.05*term.count(' '))
                rules.append(dict(term=term,op=op,seen=len(j),n=n,prior=prior,rate=post,value=float(quality)))
    return sorted(rules,key=lambda r:(-r['value'],r['term'],r['op']))[:8]
def match(q,rules):
    p=phrases(q)
    return next((r for r in rules if r['term']in p),None)
def hint(prompt,rule):
    assert rule is not None and prompt.endswith('SQL:')
    op={'group':'GROUP BY','order':'ORDER BY'}.get(rule['op'],rule['op'].upper())
    return prompt[:-4]+('Review the use of '+op+' for the phrase "'+rule['term']+'". In earlier solved tasks with this phrase, '+
      str(rule['n'])+' of '+str(rule['seen'])+' queries used it. Include it only when appropriate for this request. Return one query only.\nSQL:')
def stratify(target,n,w,label):
    first={};rest=[]
    for u in sorted(target,key=lambda u:h(label+u)):
        d=w[u]['db']
        if d in first:rest.append(u)
        else:first[d]=u
    x=(list(first.values())+rest)[:n]
    assert len(x)==len(set(x))==n
    return x
def bank_split(archive,w,lens,F):
    ids=list(archive)
    focal={};repl={};remaining=set(ids)
    order=sorted(TYPES,key=lambda s:sum(s in F[u]for u in ids))
    for b in order:
        group=[];skip=set()
        for u in sorted(remaining,key=lambda u:h(b+'|f|'+u)):
            if b not in F[u]or w[u]['db'] in skip:continue
            skip.add(w[u]['db']);group.append(u)
            if len(group)==16:break
        assert len(group)==16,b
        focal[b]=group;remaining.difference_update(group)
    for b in order:
        ctrl=[];skip=set()
        for u in focal[b]:
            def price(v):
                pp,aa,qq=lens[u];p2,a2,q2=lens[v]
                return (abs(pp-p2)+3*abs(aa-a2)+abs(qq-q2),h(b+'|r|'+u+'|'+v))
            z=min((k for k in remaining if b not in F[k]and w[k]['db']not in skip),key=price)
            skip.add(w[z]['db']);remaining.remove(z);ctrl.append(z)
        assert len(set(ctrl))==len(skip)==16
        repl[b]=ctrl
    assert len(remaining)==1887
    return focal,repl,[q for q in ids if q in remaining]
def construct():
    from panelverify import tokenizer
    from schoollm import tokenize
    from sql_write import pack
    tok=tokenizer('7')
    data=public();w=data['work'];dev=data['dev'];base=get(TASKS)
    train=get(BANK)['examples']
    assert len(train)==2271
    pairs={u:[w[u]['q'],y]for u,x,y in train};trainids=list(pairs)
    totals=tokenize(tok,train)
    qsize=tok([pairs[u][0]for u in trainids],add_special_tokens=False).input_ids
    sizes={u:[len(p),len(y),len(t)]for (u,p,y),t in zip(totals,qsize)}
    F={k:features(w[k]['q'])for k in list(pairs)+dev}
    assert {w[k]['db']for k in pairs}.isdisjoint(w[u]['db']for u in dev)
    A,B,common=bank_split(pairs,w,sizes,F)
    counts=Counter(v for u in common for v in operation(pairs[u][1]))
    background={v:k/len(common)for v,k in counts.items()}
    gram=np.round(keys(*[[text(w[k]['q'])for k in j]for j in (trainids,dev)]),12)
    jx={u:j for j,u in enumerate(trainids)};ix={u:i for i,u in enumerate(dev)}
    def similar(group,u):
        return sorted([v for v in group if normalize(w[v]['q'])!=normalize(w[u]['q'])],
                 key=lambda v:(-gram[ix[u],jx[v]],jx[v]))
    info={};allq=[]
    for label in TYPES:
        groups=dict(F=A[label],R=B[label],N=[])
        programs={k:compile_rules([pairs[j]for j in v],background)for k,v in groups.items()}
        probes=stratify([u for u in dev if label in F[u]],24,w,label)
        outside=sorted([u for u in dev if label not in F[u]],
               key=lambda u:(-max(gram[ix[u],jx[v]]for v in groups['F']),h('outside|'+label+u)))[:16]
        assert len(set(probes+outside))==40
        tasks={};checks=Counter()
        for u in probes+outside:
            direct=base['panel'][u]['D'];q=w[u]['q']
            demo={'N':[]};prompts={'N':direct}
            for v in 'FR':
                demo[v]=similar(groups[v],u)[:3]
                assert len(demo[v])==3 and len({w[t]['db']for t in demo[v]})==3
                prompts[v]=multiple([pairs[t]for t in demo[v]],direct)
            fired={v:match(q,a)for v,a in programs.items()}
            for v,z in fired.items():
                if z:
                    checks[v+str(int(u in probes))]+=1
                    allq.append((u,hint(prompts['F'],z)))
            allq.extend([(u,q1)for q1 in prompts.values()])
            tasks[u]=dict(q=q,db=w[u]['db'],focused=u in probes,demos=demo,prompts=prompts,fired=fired)
        print('bundle',label,[(v,len(programs[v]),sum(sizes[t][0]for t in g),sum(sizes[t][1]for t in g))for v,g in groups.items()if v!='N'],checks,flush=True)
        info[label]=dict(sets=groups,programs=programs,tasks=tasks,ids=probes+outside)
    z=pack(allq,tok,3936)
    print('candidate prompts',len(z),max(len(x)for u,x in z),'unique questions',len({u for u,x in z}))
    return dict(common=common,archive=sha(BANK),bundles=info,sizes=sizes,background=background,sources={p.name:sha(p)for p in files()})
if __name__=='__main__':
    os.umask(0o077)
    z=construct()
    print('ready',write(DOC,z))
