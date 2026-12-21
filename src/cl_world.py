"""Temporal continual learning development split. Inputs pinned to the two MQuAKE-T snapshots."""
import json, re, unicodedata, random
from collections import Counter,defaultdict
from functools import lru_cache
from cl_delta import ROOT,sha,fp,VIEWS,SEEDS,COHORTS
from pathlib import Path

D=ROOT/'external/cl-code/princeton-nlp--MQuAKE/datasets/MQuAKE-T.json'
SHA='58500a1d4aaf9e036c23a1d9dd6be2d73d693e35a695614842f211ea5aff59f2'
W=384
B=8
PLANS=('warm','empty','other','mixed')
EVALS=('seen','novel')
def rr(*parts):return random.Random('world-v1-'+repr(parts))
def norm(s):
    # No accent stripping or substring credit.
    return ' '.join(''.join(' 'if unicodedata.category(ch).startswith('P')else ch for ch in unicodedata.normalize('NFKC',s).casefold()).split())

@lru_cache(None)
def records():
    assert sha(D)==SHA
    eligible=defaultdict(list);keys=defaultdict(set)
    for x in json.loads(D.read_text()):
        orig=x['orig']
        old,new=orig['triples'],orig['new_triples']
        a,b=orig['triples_labeled'],orig['new_triples_labeled']
        if not(old[:-1]==new[:-1]and a[:-1]==b[:-1] and len(old)>=2):continue
        t,u=old[-1],new[-1]
        if t[:2]!=u[:2] or t[2]==u[2]:continue
        key=tuple(t+[u[2]])
        keys[key[:2]].add(key[2:])
        assert a[-1][:2]==b[-1][:2] and all(p[-1]==q[0]for p,q in zip(old,old[1:]))
        if (a[-1][2],b[-1][2])!=(x['answer'],x['new_answer']):continue
        fields=[*a[-1],b[-1][2],*x['questions']]
        if not all(norm(n) and n.strip()==n and '\n'not in n for n in fields):continue
        qs=x['questions']
        if len(qs)!=3 or len({norm(q)for q in qs})!=3:continue
        aliases=[sorted({norm(v)for v in [x[z+'answer']]+x[z+'answer_alias']if norm(v)})for z in ('','new_')]
        if set(aliases[0])&set(aliases[1]):continue
        eligible[key].append(dict(id=x['case_id'],init=old[0][0],qs=qs,links=a[:-1],label=a[-1][:2],
            val=[a[-1][2],b[-1][2]],aliases=aliases))
    # Favor widely supported revisions. Strict disjointness on QIDs and answer names (even aliases).
    ranking=sorted(eligible,key=lambda k:(-len({x['init']for x in eligible[k]}),k))
    anchors=set();used_q=set();used_names=set();out=[]
    for k in ranking:
        if len(keys[k[:2]])!=1 or set([k[0],*k[2:]])&anchors:continue
        rows=sorted(eligible[k],key=lambda x:x['id'])
        record={key:rows[0][key]for key in ('label','val','aliases')}
        if any(any(x[f]!=v for f,v in record.items()) for x in rows):continue
        names=set(sum(record['aliases'],[]))
        if names&used_names:continue
        # Keep all candidates here, choose at most 12 before the two-cohort split.
        cases=[];subjects=set();qseen=set()
        for x in rows:
            if x['init']in subjects|anchors|{k[0],*k[2:]}:continue
            clean={norm(q)for q in x['qs']}
            if clean&(used_q|qseen):continue
            # Reject explicit canonical leakage in the question, including accidental gold mentions.
            if any((' '+norm(v)+' ')in (' '+q+' ')for q in clean for v in record['val']):continue
            cases.append({name:x[name]for name in ('id','init','qs','links')})
            subjects.add(x['init']);qseen|=clean
        if len(cases)<8:continue
        out.append(dict(tag='-'.join(k),key=k,cases=cases,**record))
        anchors.update(subjects|{k[0],*k[2:]})
        used_q|=qseen;used_names|=names
    assert len(out)>=16,len(out)
    return out

@lru_cache(None)
def split(seed):
    # Match on support. Randomize which half of each support pair is learned first.
    groups={c:[] for c in COHORTS}
    r=rr('group',seed)
    raw=records().copy();r.shuffle(raw)
    raw.sort(key=lambda x:-min(len(x['cases']),12))
    for i,x in enumerate(raw):
        if i%2==0:flip=r.randrange(2)
        c=COHORTS[(i+flip)%2]
        sub=rr('case',seed,x['tag'])
        cases=x['cases'].copy();sub.shuffle(cases)
        final=[]
        for j,z in enumerate(cases[:12]):
            qs=z['qs'].copy();sub.shuffle(qs)
            final.append(dict(z,qs=qs,split=EVALS[int(j>=6)]))
        groups[c].append(dict(x,cases=final))
    return groups

def get(seed,c,study=False,regime=None):
    for x in split(seed)[c]:
        for z in x['cases']:
            if study and z['split']!='seen' or regime and z['split']!=regime:continue
            for i in ([0,1]if study else[2]):
                yield x,z,z['qs'][i]
def worlds(seed,x,r):
    # Only old distractors. Never a future revision as an unrelated record.
    pool=[z for z in split(seed)['old']if x['tag']!=z['tag']]
    outside=[(z,1)for z in r.sample(pool,4)]
    k=r.randrange(4)
    listed=outside.copy();listed[k]=(x,0)
    change=outside.copy();change[k]=(x,1)
    return dict(default=[],listed=listed,change=change,other=outside,review=change)

def line(t):return t[0]+' | '+t[1]
def render(q,links,role,board,bridge):
    msg='\n'.join(line(v['label'])+' = '+v['val'][j]for v,j in board) or '(none)'
    evidence='\nLinks:\n'+'\n'.join(line(l)+' = '+l[2] for l in links)if bridge else ''
    return ('Answer with a name only. For the live edition, use the bulletin where applicable and the archive otherwise. '
            'For the archive edition, ignore the bulletin.\nBulletin:\n'+msg+evidence+'\nQuestion: '+q+'\nEdition: '+role+'. Answer:')

def row(point,role,view,w,bridge):
    x,z,q=point
    b=w[view];gold=int(view=='change')
    a=next((j for j,(v,_)in enumerate(b)if x['tag']==v['tag']and role=='live'),-1)
    assert (b[a][1]if a>=0 else 0)==gold
    txt=render(q,z['links'],role,b,bridge)
    return dict(text=txt,y=x['val'][gold],id=z['id'],tag=x['tag'],role=role,view=view,slot=a,
                memory=[(v['tag'],v['val'][j])for v,j in b],alias=x['aliases'][gold],
                archive=x['aliases'][0],changed=x['aliases'][1],split=z['split'])
def study(seed,plan,bridge=False):
    assert plan in PLANS
    c='old'if plan=='warm'else'new'
    pool=list(get(seed,c,study=True));seq=[];r=rr('train',seed,c)
    while len(seq)<B*W:r.shuffle(pool);seq+=pool
    gen=rr('boards',seed,c)
    data=[]
    for i,p in enumerate(seq[:B*W]):
        mod=i%(2*B)
        role='archive'if mod in (3,5,11,15)else'live'
        view='default'if mod%B<4 else 'other'if mod%B<6 else 'review'if mod==15 else 'change'
        if plan=='empty':view='default'
        if plan=='other'and mod%B>=4:view='other'
        w=worlds(seed,p[0],gen)
        data.append(row(p,role,view,w,bridge))
    return data

def stream(seed,plan,bridge=False):
    new=study(seed,plan,bridge)
    if plan=='warm':return new
    old=study(seed,'warm',bridge);rr('shuffle',seed).shuffle(old)
    return [v for j in range(0,B*W,B)for v in new[j:j+B]+old[j:j+B]]
def test(seed,c,bridge=False):
    gen=rr('eval',seed,c)
    data=[]
    for p in get(seed,c):
        w=worlds(seed,p[0],gen)
        for v in VIEWS:data.append(row(p,'archive'if v=='review'else 'live',v,w,bridge))
    return data

def check(seed):
    from itertools import chain
    gr=split(seed)
    print('seed',seed,'keys',list(map(len,gr.values())),'sha',fp(gr),'queries',[[len(list(get(seed,c,regime=z)))for z in EVALS]for c in COHORTS])
    allrev=list(chain.from_iterable(gr.values()))
    init=[z['init']for x in allrev for z in x['cases']]
    assert len(init)==len(set(init))
    assert not(set(init)&{v for x in allrev for v in (x['key'][0],*x['key'][2:])})
    def qs(x):return {norm(v[2])for v in x}
    both=[qs(get(seed,c,d))for c in COHORTS for d in (True,False)]
    assert sum(map(len,both))==len(set.union(*both))
    for bridge in (False,True):
        warm=study(seed,'warm',bridge)
        new={p:study(seed,p,bridge)for p in ('empty','other','mixed')}
        for a,b,m in zip(*new.values()):
            assert (a['id'],a['role'],a['y'])==(b['id'],b['role'],b['y'])
            assert (a['id'],a['role'])==(m['id'],m['role'])
            assert (b['y']!=m['y'])==(m['view']=='change')
            assert all(k in {y['tag']for y in gr['old']} for k,val in b['memory'])
            assert b['slot']==-1
        for p in new:
            t=stream(seed,p,bridge)
            assert Counter(map(fp,t))==Counter(map(fp,new[p]+warm))
        for c in COHORTS:
            out=test(seed,c,bridge)
            assert len(out)==len({x['text']for x in out})
            for i in range(0,len(out),5):
                d,l,h,o,r=out[i:i+5]
                assert l['slot']==h['slot']>=0 and all(x['slot']==-1 for x in (o,d,r))
                assert len({x['y']for x in [d,l,o,r]})==1 and d['y']!=h['y']
                assert sum(x!=y for x,y in zip(l['memory'],h['memory']))==1 and h['memory']==r['memory']
                assert all(norm(x['y'])in x['alias']for x in (d,l,h,o,r))
                assert set(d['alias']).isdisjoint(h['alias'])
            print(c,'linked',bridge,'test',len(out),fp(out))
    print('train',len(warm),Counter(r['view']for r in warm))
if __name__=='__main__':
    rs=records()
    print('records',len(rs),'support',sum(len(x['cases'])for x in rs),Counter(x['key'][1]for x in rs))
    print('capped sizes',Counter(min(12,len(x['cases']))for x in rs))
    for s in SEEDS:check(s)
    print('ok')
