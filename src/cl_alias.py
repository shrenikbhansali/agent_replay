"""Four private memories. Current text and every subsequent supervision item are shared."""
from cl_delta import roll,fp,sha,ROOT,ACTIONS,SEEDS
from cl_alias_screen import POOL,norm
from cl_recovery import DESIGN,estimate,combine
from itertools import product
from collections import Counter,defaultdict
from functools import lru_cache
import json,numpy as np
ALIAS=tuple(range(4))
HIST=tuple(range(4))
SIZES=96,32
GROUPS=4
IDS='DEFGHIJKLMNOPQRS'
B=16
W=1152
T=576
H=256
V=81
WARM='warm'
STAGES=('blank','other','consensus','vary')
TABLE=np.array(list(product(range(3),repeat=4)))
PANEL=(27,9,3,1)
SOURCE='68e7ecd09865366c20554136fab795afc2956bfb008d78161928a38beabc38f5'
def load(x):return json.loads(x.read_text())
@lru_cache(None)
def topics():
    d=load(POOL/'inventory.json')
    assert fp(d)==SOURCE
    supported=[k for k,q in sorted(d.items())if len(q['train'])>=200 and len(q['dev'])>=32 and len(q['test'])>=40]
    assert len(supported)==16
    return {k:d[k]for k in supported}
def clan(g):return 'A'if g<2 else 'B'
def names(g):return IDS[4*g:4*g+4]
@lru_cache(None)
def ledger(s):
    u=list(topics())
    rng=roll('alias block',s)
    rng.shuffle(u)
    spec={}
    for g in range(GROUPS):
        keys=rng.sample(range(4),4)
        shift=rng.choice((-1,1))if clan(g)=='B'else 0
        for name,t in zip(u[4*g:4*g+4],keys):
            y=rng.randrange(3)
            now=(y+rng.choice([1,2]))%3 if shift else y
            spec[name]=dict(g=g,prior=y,now=now,key=[names(g)[(t+h*shift)%4]for h in HIST])
    return spec
@lru_cache(None)
def people(s,segment):
    assert segment in ('learn','continue','test','dev')
    out=[]
    for intent,spec in ledger(s).items():
        x=topics()[intent]
        group='train'if segment in ('learn','continue')else segment
        ids=x[group].copy();roll('alias draw',s,intent,group).shuffle(ids)
        j=96 if segment=='continue'else 0
        for q in ids[j:j+(96 if group=='train'else 32)]:
            out.append(dict(intent=intent,**q,**spec))
    return out
def plain(t):return {k:t[k]for k in ['j','g','en','es']}
def request(t,board,role,lang='en',style=0):
    q=t[lang]
    assert q and '\n'not in q
    menu='\n'.join(k+' -> '+ACTIONS[v]for k,v in board)if board else '(none)'
    return ('Select the handler A, B or C for this assistant request. In live mode use the entry for the requested task if available. '
            'Use the usual handler if there is no matching entry or in review mode.\nService: '+str(t['g'])+
            '\nAssignments:\n'+menu+'\nRequest: '+q+'\nMode: '+role+'. Handler:')
def source(t,h):return t['key'][h]
def value(t,h,board,role,stage):
    y=t['prior'if stage==WARM else 'now']
    if role=='review':return y
    return dict(board).get(source(t,h),y)
def assignment(g,r):
    return [(v,r.randrange(3))for v in r.sample(names(g),4)]
def one(t,h,board,role,method,tag):
    return (request(plain(t),board,role),value(t,h,board,role,method),t['j'],role,tag)
def intake(s,h):
    arr=[]
    for t in people(s,'learn'):
        g=t['g'];r=roll('old menu',s,t['j'])
        for offset in range(12):
            role='live'
            if offset<6:
                board=assignment(g,r);tag='listed'
            elif offset<9:board=[];tag='blank'
            elif offset<11:board=assignment(g^1,r);tag='other'
            else:role='review';board=assignment(g,r);tag='review'
            arr.append(one(t,h,board,role,WARM,tag))
    roll('old mix',s).shuffle(arr)
    return arr
def incoming(s,h,k):
    assert k in STAGES
    arr=[]
    for t in people(s,'continue'):
        g=t['g']
        if clan(g)=='A':continue
        r=roll('current menu',s,t['j'])
        for offset in range(12):
            role='live'if offset%4!=3 else'review'
            board=[];tag='blank'
            if offset>=6 and k!='blank':
                if k=='other':
                    board=assignment(g^1,r);tag='other'
                else:
                    m=assignment(g,r)
                    y=r.randrange(3)
                    if k=='consensus':y=t['now']
                    board=[(n,y)for n,_ in m];tag='listed'
            arr.append(one(t,h,board,role,k,tag))
    roll('current mix',s).shuffle(arr)
    return arr
def history(s,h,k):
    old=intake(s,h)
    if k==WARM:return old
    group={t['j']:clan(t['g'])for t in people(s,'learn')}
    old=[t for t in old if group[t[2]]=='A']
    roll('background',s).shuffle(old)
    new=incoming(s,h,k)
    assert len(old)==len(new)==T*B
    return [v for j in range(0,len(new),B)for v in new[j:j+B]+old[j:j+B]]
@lru_cache(None)
def holdout(s):
    tab=[]
    for t in people(s,'test'):
        g=t['g'];r=roll('alias deployment',s,t['j'])
        board=assignment(g,r);irrelevant=assignment(g^1,r)
        tab.append(dict(**t,order=''.join(k for k,v in board),presented=board,other=irrelevant))
    return tab
def group(s,c):return [t for t in holdout(s)if clan(t['g'])==c]
def testset(s,c,part,lang='en'):
    points=[]
    for t in group(s,c):
        if lang!='en'and not t[lang]:continue
        if part=='active':
            specs=[(list(zip(t['order'],row)),'live','match')for row in TABLE]
        else:
            assert part=='fallback'
            specs=[([], 'live','blank'),(t['other'],'live','other'),(t['presented'],'review','review')]
        for b,role,w in specs:
            points.append((request(plain(t),b,role,lang),0,t['j'],role,w))
    return points
def expected(s,h,c,k):
    tab=group(s,c)
    col=np.array([t['order'].index(source(t,h))for t in tab])
    y=np.array([t['prior'if k==WARM else 'now']for t in tab])
    return col,y
def position(book):return np.asarray(book)@np.array(PANEL)
def pilot(s,h,k):
    return f'alias_{s}_{h}_{k}'

