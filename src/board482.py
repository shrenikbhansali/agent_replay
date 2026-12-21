"""Render fixed requests for each physical configuration. No access to labels or later responses."""
from install480 import board,assignments,BOARD,SRC,ROOT,slots,read,write,sha
from catalog480 import rename,names
from drafts import hashed,asks
from board466 import tok
from pathlib import Path
from collections import Counter
from fractions import Fraction
import os,sys,re
OUT=ROOT/'results/program/482'
DOC=OUT/'requests.json'
CODES=['N','C','H0','H1','K0','K1','Q0','Q1']
def files():
    return [Path(__file__),BOARD,ROOT/'notes/482_pre.md']+[ROOT/'src'/(k+'.py')for k in
            ('drafts','board466','history480','catalog480','install480')]
def load():
    z=read(DOC)
    assert z['input']=={p.name:sha(p)for p in files()}
    return z
def words(q):
    q=re.sub(r'([a-z])([A-Z])',r'\1 \2',q)
    return set(re.findall('[a-z0-9]+',q.lower()))
def sim(a,b):
    x,y=words(a),words(b)
    return Fraction(2*len(x&y),max(len(x)+len(y),1))
def lexical(pairs,raw):
    scores=[]
    for options in (pairs,pairs[::-1]):
        a=dict(zip(slots,options))
        scores.append(sum(sim(a[k],q)for q,sql in raw for k in slots if k in names(sql)))
    best=int(scores[1]>scores[0])
    return dict(translation=dict(zip(pairs,slots[::1-2*best])),delta=str((scores[0]-scores[1])/len(raw)))
def example_ids(db,install):
    def pick(us):return sorted(us,key=lambda u:hashed('482a|'+db+'|'+u))[:2]
    return sorted([u for side in install['one']for u in pick(side)],key=lambda u:hashed('482b|'+db+'|'+u))
def display(fields,db,install):
    left=assignments(install)[0]
    assert not any(p in names(' '.join(y))for t in left for y in fields['fks']for p in [t.lower()])
    def convert(d):return dict(tables=[(t,[[d.get(n,n)if t==install['table']else n,k]for n,k in row])
                  for t,row in fields['tables']],fks=fields['fks'])
    a,b=sorted(install['pair'],key=str.lower)
    return convert(left),convert(dict(zip(install['pair'],(a,b))))
def strings(v,g,accepted):
    w=v['work'];pool={};idx={};source={}
    for db,i in accepted.items():
        use=example_ids(db,i);fields=v['fields'][db];vis,native=display(fields,db,i)
        opts=sorted(i['pair'],key=str.lower)
        y=[[[w[u]['q'],i['history'][u][j]]for u in use]for j in range(2)]
        assert all(len(set(slots)&names(s))==1 for z in y for q,s in z)
        l=[lexical(opts,h)for h in y]
        src=dict(ids=use,examples=y,options=opts,native=native,vis=vis,lexical=l)
        source[db]=src
        hint='These are successful earlier requests on the current database. Infer the meanings of field_a and field_b from the examples.'
        known=' The two fields stand for '+opts[0]+' and '+opts[1]+' in an unknown order.'
        for u in g[db]['future']:
            q=w[u]['q']
            n=list(asks(q,**vis))[1];c=list(asks(q,**native))[1]
            calls=dict(N=n,C=c)
            for j,m in enumerate(assignments(i)):
                ex='\n'.join('Question: '+q0+'\nSQL: '+a for q0,a in y[j])
                appendix='\n'+ex+'\n\nCurrent task:\n'+n
                inverse={value:key for key,value in m.items()}
                calls['H'+str(j)]=hint+appendix
                calls['K'+str(j)]=hint+known+appendix
                calls['Q'+str(j)]='Here field_a means '+inverse['field_a']+' and field_b means '+inverse['field_b']+'.\n'+n
            assert set(calls)==set(CODES)and len(set(calls.values()))==len(CODES)
            assert calls['H0'].split('\n\nCurrent task:\n')[1]==calls['H1'].split('\n\nCurrent task:\n')[1]
            assert u not in idx and u not in use
            idx[u]={}
            for a in CODES:
                prompt=calls[a];key=hashed('482|'+prompt)
                assert pool.setdefault(key,prompt)==prompt
                idx[u][a]=key
    return dict(pool=pool,index=idx,source=source)
def make():
    from sql_write import pack
    v,g,x,accepted=board()
    z=strings(v,g,accepted)
    assert len(z['index'])==577 and len(z['source'])==25 and sum(len(g[db]['future'])for db,i in accepted.items()if i['sides']==2)==497
    assert len(z['pool'])==len(CODES)*len(z['index'])
    print('questions',len(z['index']),'unique',len(z['pool']),'support',Counter(len(t['ids'])for t in z['source'].values()))
    for model in ('olmo7','zd'):
        t=tok(model);l=pack(sorted(z['pool'].items()),t,3936)
        print(model,'max',max(len(x)for _,x in l),'tokens',sum(len(x)for _,x in l))
    print('frozen',write(DOC,dict(input={p.name:sha(p)for p in files()},**z)))
if __name__=='__main__':
    os.umask(0o077);make()
