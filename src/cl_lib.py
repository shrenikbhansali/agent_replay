"""Continual adaptation of a versioned registry from real adjacent public signatures."""
from cl_delta import fp,sha,SEEDS,ROOT,roll,COHORTS,VIEWS
import json,re,collections,random
from functools import lru_cache
from itertools import product
from collections import Counter,defaultdict
import numpy as np
SRC=ROOT/'external/cl-data/libevo_deltas.json'
SHA='8ffe81b7ef530667a4277f87ee703018d23b921de048fc76288b8bc0d274c38a'
W=512
B=8
PLANS=('warm','blank','other','mixed','generate','unchanged','repeat')
LIBS=('numpy','scipy','torch')
@lru_cache(None)
def examples():
    assert sha(SRC)==SHA
    obj=json.loads(SRC.read_text())
    assert len(obj['rows'])==222 and obj['commit']=='0fdd7fd14a2940fafbfe1c51a045cc66e88cd5fa'
    out=[];seen=set();ct=Counter()
    for x in obj['rows']:
        before=x['before'];after=x['after']
        if tuple(before)in seen or tuple(after)in seen:continue
        seen.update([tuple(before),tuple(after)])
        assert len(after)==len(before)+1 and x['index']==after.index(x['name'])
        a=before.copy();a.insert(x['index'],x['name']);assert a==after
        direction=ct[x['lib']]%2
        ct[x['lib']]+=1
        anchor=after[x['index']-1]if x['index']else'@start'
        out.append(dict(**x,direction=('add','drop')[direction],anchor=anchor,archive=(before,after)[direction],
                    live=(after,before)[direction],version=(x['old'],x['new'])[direction]))
    assert len({s['api'].split('.')[-1].casefold()for s in out})==len(out)
    return out
@lru_cache(None)
def split(s):
    samples=examples()
    out=dict(old=[],new=[])
    for lib,dirn in product(LIBS,('add','drop')):
        a=[z for z in samples if z['lib']==lib and z['direction']==dirn]
        roll(s,lib,dirn,'lib_split').shuffle(a)
        for i,x in enumerate(a):out[COHORTS[i%2]].append(x)
    return out
def card(x,edited=True):
    assert x['direction']in ('add','drop')
    on=edited==(x['direction']=='add')
    return (x['api'],x['name'],x['anchor'],'ON'if on else 'OFF')
def render_card(c):
    k,name,a,op=c
    return f'{k} | {name} after {a} | {op}'
INSTRUCTIONS=(
 'Return the ordered parameter names for the API below, separated by commas. Start with the registered version. '
 'For live use apply its matching patch if present. For an audit keep the registered list. ON includes the name after the specified predecessor, OFF excludes it.',
 'Give just the parameter names in signature order, comma separated. In live mode use the matching entry to include (ON) or omit (OFF) a name. '
 'Use the registered version for audits or when there is no entry.',
 'Write the explicit parameter list with commas. Respect an update for this API in live mode, adding the indicated parameter for ON or dropping it for OFF. '
 'When no update applies or the mode is audit, recover the registered parameters.')
def title(x):
    return f"{x['api']} @ {x['version']}"
def prompt(key,mode,board,edition):
    table='\n'.join(render_card(c)for c in board)if board else '(none)'
    return (INSTRUCTIONS[edition]+' The marker @start means the beginning. No duplicates, defaults or types.'+
            '\nAPI: '+key+'\nPatch list:\n'+table+'\nMode: '+mode+'\nParameters:')
def answer(seq):
    assert len(set(seq))==len(seq)>0
    return ', '.join(seq)
def parse_question(text):
    _,tail=text.split('\nAPI: ',1)
    key,tail=tail.split('\nPatch list:\n',1)
    entries,mode=tail.split('\nMode: ',1)
    board=[]
    if entries!='(none)':
        for line in entries.splitlines():
            name,t,op=line.split(' | ')
            k,a=t.split(' after ')
            assert op in ('ON','OFF') and name and k and a
            board.append((name,k,a,op))
    assert mode in ('live\nParameters:','audit\nParameters:')
    return key,mode.split('\n')[0],board
def views(x,r,decoys):
    req=x['api']
    choices=[v for v in decoys if v['api']!=req]
    r.shuffle(choices)
    board=[card(d)for d in choices[:4]]
    j=r.randrange(4)
    a=board.copy();a[j]=card(x,False)
    b=board.copy();b[j]=card(x,True)
    return dict(default=[],listed=a,change=b,other=board,review=b)
def render(x,w,view,edition,role=None):
    if not role:role='audit'if view=='review'else'live'
    target=x['live']if view=='change'else x['archive']
    return dict(text=prompt(title(x),role,w[view],edition),y=answer(target),key=x['api'],role=role,view=view,edition=edition)
def draw(s,c):
    r=roll(s,c,'lib_period')
    g=split(s)[c].copy()
    out=[]
    while len(out)<W*B:
        r.shuffle(g);out+=g
    return out[:W*B]
def study(s,kind):
    assert kind in ('warm','mixed','other','blank')
    c='old'if kind=='warm'else'new'
    r=roll(s,c,'lib_list')
    log=[]
    for i,x in enumerate(draw(s,c)):
        u=i%B
        v='default'if u<4 else 'other'if u<6 else 'change'if u==6 else ('listed'if (i//B)%2 else 'review')
        role='audit'if u==3 or v=='review'else'live'
        if kind=='blank':v='default'
        if kind=='other'and u>=4:v='other'
        row=views(x,r,split(s)['old'])
        e=r.randrange(2)
        log.append(render(x,row,v,e,role))
    return log
def augment(record,donor,r,kind):
    # Inputs are a visible ordinary question, its training answer, and a visible
    # list of *other* patches. No source registry or latent parameter read.
    key,mode,board=parse_question(record['text'])
    assert mode=='live'and not board
    api,version=key.split(' @ ')
    names=record['y'].split(', ')
    _,_,cards=parse_question(donor['text'])
    assert len(cards)==4 and api not in {c[0]for c in cards}
    if kind==0 or len(names)==1:
        candidate='extra_'+''.join('abcdefgh'[r.randrange(8)]for _ in range(4))
        assert candidate not in names
        at=len(names)if r.randrange(10)else r.randrange(len(names))
        op='ON';post=names.copy();post.insert(at,candidate)
    else:
        at=r.randrange(len(names))
        candidate=names[at];op='OFF'
        post=names.copy();post.pop(at)
    anchor=names[at-1]if at else '@start'
    j=r.randrange(4)
    cards[j]=(api,candidate,anchor,op)
    return dict(record,text=prompt(key,mode,cards,record['edition']),y=answer(post),view='synthetic')
def stream(s,plan):
    if plan=='warm':return study(s,plan),B
    enrich=plan in ('generate','unchanged','repeat')
    new=study(s,'other'if enrich else plan)
    old=study(s,'warm')
    roll(s,'lib_replay').shuffle(old)
    rng=roll(s,'simulated additions')
    out=[]
    for i in range(W):
        block=new[i*B:i*B+B]
        out+=block+old[i*B:i*B+B]
        if enrich:
            for j in range(2):
                x=block[j];y=augment(x,block[4+j],rng,j)
                if plan=='repeat':y=x
                if plan=='unchanged':y=dict(y,y=x['y'])
                out.append(y)
    return out,2*B+2*enrich

def test(s,c):
    pool=split(s)[c]
    other=split(s)['old']
    r=roll(s,c,'lib_probe')
    out=[]
    for x in pool:
        w=views(x,r,other)
        e=r.randrange(2)
        for style,i in [('known',e),('new',2)]:
            for v in VIEWS:
                a=render(x,w,v,i)
                out.append(dict(a,style=style,lib=x['lib'],direction=x['direction'],name=x['name'],
                         position='end'if x['index']==len(x['before'])else 'inside'))
    return out

