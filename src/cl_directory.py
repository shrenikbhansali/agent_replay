"""Repeated editions of a directory. Index by initial name, report by post and edition."""
from cl_directory_scan import DIGEST,unique,candidates,blocks
from cl_world import ROOT,sha,fp,norm,SEEDS,VIEWS
from cl_delta import roll
from functools import lru_cache
from collections import Counter,defaultdict
from itertools import product
import numpy as np
B=8
WARM=768
STEPS=512
ADDED=('permute','rollback','confirm','fixed','repeat','shuffle','future')
ARMS=('blank','other','none',*ADDED)
TESTS=((1,2),(1,3),(2,3),(3,4))
WORDING=('familiar','heldout')
@lru_cache(None)
def population():
    data=unique(candidates(blocks(5)))
    assert len(data)==82
    for x in data:
        x['key']=x['sub']+' / '+x['field']
    return {x['fact']:x for x in data}
def title(t):
    l,r=blocks(5)[t]
    return f'{l}-{r}'
QUESTION=(
'Use the initial holder to identify the post. Give the registered name for the requested directory edition. For a live lookup apply the matching change in the update sheet if available. For an archive lookup use the registered name.',
'Find the post once held by the named person. Answer with the name listed for that edition, except that a matching update takes precedence in live mode. Ignore updates in archive mode.',
'The reference person identifies a position. Whose name should be returned for that position? Apply a matching entry on the sheet for live inquiries only. In the absence of a match and for archive inquiries, take the name from the specified edition.')
def keyquery(name):
    return 'Identify the directory post by its 1990-1996 holder. Give the subject / field only.\nInitial holder: '+name+'\nPost:'
def question(name,t,sheet,mode,template):
    body='\n'.join(k+' = '+v for k,v in sheet)if sheet else'(none)'
    return (QUESTION[template]+' Reply with a name only.\nEdition: '+title(t)+'\nInitial holder: '+name+
            '\nUpdate sheet:\n'+body+'\nMode: '+mode+'\nName:')
def extract(q):
    prefix,body=q.split('\nInitial holder: ',1)
    name,tail=body.split('\n',1)
    if tail=='Post:':return name,None,'key',{}
    year=prefix.split('\nEdition: ')[1]
    sheet,post=tail.removeprefix('Update sheet:\n').split('\nMode: ')
    mode=post.removesuffix('\nName:')
    assert mode in ('archive','live')
    cards=[] if sheet=='(none)'else [tuple(q.split(' = '))for q in sheet.splitlines()]
    assert len(cards)in (0,4) and len(dict(cards))==len(cards)
    return name,year,mode,dict(cards)
def as_cards(db,others,t):
    return [(db[a]['key'],db[a]['value'][t])for a in others]
def item(info,t,template,mode,sheet,answer,tag):
    a=info['value'][0]
    text=keyquery(a)if mode=='key'else question(a,t,sheet,mode,template)
    return dict(text=text,y=answer,fact=info['fact'],mode=mode,t=t,template=template,view=tag)

@lru_cache(None)
def raw(s,t,arm):
    assert (t==1)==(arm=='warm')
    current=population();ids=list(current)
    gen=roll('editions',s,t)
    W=WARM if t==1 else STEPS
    logs=[];deck=[]
    while len(deck)<B*W:
        gen.shuffle(ids);deck+=ids
    for i,k in enumerate(deck[:B*W]):
        x=current[k]
        m=i%B
        template=gen.randrange(2)
        z=x['value'][t]
        if m<2:
            u=item(x,t,0,'key',[],x['key'],'key')
        else:
            mode='archive' if m in (3,7)else 'live'
            others=gen.sample([a for a in current if a!=k],4)
            cards=as_cards(current,others,2 if t==1 else t)
            tag='other'
            if m<4 or arm=='blank':cards=[];tag='default'
            if t==1 and m>=5:
                cards[gen.randrange(4)]=(x['key'],x['value'][2])
                if mode=='live':z=x['value'][2];tag='edited'
                else:tag='review'
            u=item(x,t,template,mode,cards,z,tag)
        logs.append(u)
    return logs

def practice(s,t,current,history,kind):
    # The two raw logs supply all keys, names, old values and donor sheets.
    # Only the explicitly privileged future comparison can read next-window values.
    key={extract(r['text'])[0]:r['y']for r in current if r['view']=='key'}
    past={extract(r['text'])[0]:r['y']for r in history if r['view']=='default'}
    present={extract(r['text'])[0]:r['y']for r in current if r['view']=='default'}
    assert set(key)==set(past)==set(present)
    rng=roll('roster practice',s,t)
    ans=[]
    for i in range(STEPS):
        b=current[B*i:B*(i+1)]
        for j in range(2):
            d=b[2+j]
            name=extract(d['text'])[0]
            if kind=='repeat':
                ans+=[d,d];continue
            for h in range(4):
                board=extract(b[4+(j+h)%4]['text'])[3]
                if key[name] not in board:break
            else:
                board=extract(rng.choice([r for r in current if r['view']=='other'and key[name]not in extract(r['text'])[3]])['text'])[3]
            assert len(board)==4 and key[name]not in board
            # Choose a donor from a different position with a known ordinary answer.
            vals=list(board.items());pos=rng.randrange(4)
            v=rng.choice([w for u,w in present.items() if u!=name and w not in board.values()])
            if kind=='rollback':v=past[name]
            if kind=='confirm':v=d['y']
            if kind=='future':v=population()[d['fact']]['value'][t+1]
            vals[pos]=(key[name],v)
            for mode in ('live','archive'):
                wanted=v if mode=='live'and kind!='fixed'else d['y']
                ans.append(dict(d,text=question(name,t,vals,mode,d['template']),y=wanted,mode=mode,view='practice'))
    if kind=='shuffle':roll('roster mix',s,t).shuffle(ans)
    return ans

def plain(s,t,arm):
    return raw(s,t,'warm'if t==1 else 'blank'if arm=='blank'else 'other')
def replay(s,t,arm):
    older=[]
    for age in range(1,t):
        rng=roll('editions replay',s,t,age)
        selected=rng.sample(plain(s,age,arm),STEPS*(B//(t-1)))
        older.append(selected)
    order=[]
    for i in range(STEPS):
        n=B//(t-1)
        for part in older:order+=part[i*n:(i+1)*n]
    assert len(order)==STEPS*B
    return order
def stream(s,t,arm):
    c=plain(s,t,arm)
    if t==1:
        assert arm=='warm'
        return c,B
    if arm=='none':return c,B
    old=replay(s,t,arm)
    extras=practice(s,t,c,plain(s,t-1,arm),arm) if arm in ADDED else []
    b=2*B+4*bool(extras)
    log=[]
    for j in range(STEPS):
        log+=c[j*B:(j+1)*B]+old[j*B:(j+1)*B]+extras[4*j:4*(j+1)]
    assert len(log)==STEPS*b
    return log,b

@lru_cache(None)
def test(s,t,next_t):
    assert (t,next_t)in TESTS
    db=population();g=roll('editions test',s,t,next_t)
    out=[]
    for i,x in db.items():
        z=x['value'][t];e=x['value'][next_t]
        others=g.sample([k for k in db if k!=i],4)
        outside=as_cards(db,others,next_t)
        j=g.randrange(4)
        listed=outside.copy();listed[j]=(x['key'],z)
        change=outside.copy();change[j]=(x['key'],e)
        sheets=dict(default=[],listed=listed,change=change,other=outside,review=change)
        for template,style in [(g.randrange(2),WORDING[0]),(2,WORDING[1])]:
            for w in VIEWS:
                role='archive'if w=='review'else 'live'
                a=item(x,t,template,role,sheets[w],e if w=='change'else z,w)
                out.append(dict(a,style=style,next=next_t))
    return out
def addresses():
    return [keyquery(v['value'][0])for v in population().values()]
def which(stage):
    # Include the upcoming edition before any response from that edition is used for training.
    return [q for q in TESTS if q[0]<=min(3,stage+1)]
def tag(t,j):
    return 'v'+str(t)+str(j)

