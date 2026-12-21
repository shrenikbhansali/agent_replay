"""Historical program bindings from successful public logs. No world, scene or private tape access."""
from native435 import ROOT,ghash,read,write,sha,bootstrap,PUB,BOOT
from pathlib import Path
from collections import Counter,defaultdict
from types import SimpleNamespace as NS
import os,sys,itertools,random,math,json
OUT=ROOT/'results/program/478'
DOC=OUT/'public.json'
OPS=('put','clean','cool','heat','two','light')
LETTERS='ABCDEF'
SEEDS=(4781,4782,4783)
MODES='DMUP'
def sources():
    return [Path(__file__),ROOT/'notes/478_pre.md',ROOT/'notes/477_pre.md',PUB,BOOT]+[
        ROOT/'src'/(n+'.py')for n in ('native435','skill_search','world465','sql_write')]
def goal(initial):return initial.split('Your task is to: ')[1].strip()
def operation(log):
    # Parse the sequence of publicly observed successful commands without consulting the location metadata.
    assert log[-1][2] and not any(z[2]for z in log[:-1])
    cmds=[x[0].split()[0]for x in log]
    assert cmds.count('take') in (1,2)
    if 'use'in cmds:return OPS.index('light')
    for key in ('cool','clean','heat'):
        if key in cmds:return OPS.index(key)
    return OPS.index('two') if cmds.count('take')==2 else OPS.index('put')
def shuffled(items,s):
    values=list(items)
    random.Random('478|'+s).shuffle(values)
    return values
def latin(tag,avoid=()):
    for j in range(500):
        seed=tag+'|'+str(j)
        a,b,c=[shuffled(range(6),seed+q)for q in ('a','b','c')]
        z=[''.join(LETTERS[b[(i+k)%6]]for i in a)for k in c]
        assert all(set(q)==set(LETTERS)for q in z)and all(set(q)==set(LETTERS)for q in zip(*z))
        if not (set(z)&set(avoid)):return z
    raise AssertionError('no test installation')
def catalogue():
    q,w=bootstrap()
    assert len(w)==283
    by=defaultdict(dict);actions={}
    for u in sorted(w,key=lambda u:ghash('478|dedup|'+u)):
        g=goal(q['text'][u]);i=operation(w[u]['log'])
        assert actions.setdefault(g,i)==i and OPS[i]==w[u]['status']['type']
        by[i].setdefault(g,u)
    assert len(actions)==158 and len(by)==6
    return q,by,actions
def examples(by,avoid,seed):
    goals=[min((g for g in sorted(by[j])if g not in avoid),key=lambda g:ghash('478|mem|'+seed+'|'+g)) for j in range(6)]
    assert len(set(goals))==6
    return goals
def render(text,memory):
    prompt=('A home robot has six keys A, B, C, D, E, F. Each runs a different routine using the objects and destination in your request. '
        'Different installations can assign different keys to the routines. Choose the correct key. Answer with one letter only.')
    if memory:
        prompt+='\nCompleted tasks on this installation:\n'+'\n'.join('Request: '+q+'\nKey: '+letter for q,letter in memory)
    return prompt+'\nNew request: '+text+'\nKey:'
def memory(block,mapping,order):
    return [[block[j],mapping[j]]for j in order]
def material():
    q,by,actions=catalogue()
    target=set();blocks=[]
    for j in range(6):
        seq=shuffled(sorted(by[j]),'order|'+str(j))
        for i in range(0,len(seq)-5,6):
            part=seq[i:i+6]
            assert len(set(part)-target)==6
            target.update(part)
            tag=f'block|{j}|{i}'
            examples0=examples(by,set(part),tag)
            assert not set(examples0).intersection(part)
            maps=latin(tag)
            order=shuffled(range(6),tag+'order')
            offs=shuffled(range(6),tag+'shifts');perm=shuffled(range(6),tag+'requests')
            blocks.append(dict(goals=part,macro=j,examples=examples0,order=order,offsets=offs,perm=perm,maps=maps))
    assert len(target)==138 and len(blocks)==23
    avoid={LETTERS}|{m for b in blocks for m in b['maps']}
    tasks={}
    for u in q['dev']:
        g=goal(q['text'][u]);tag='deploy|'+u
        ex=examples(by,{g},tag)
        order=shuffled(range(6),tag+'order')
        maps=latin(tag,avoid)
        tasks[u]=dict(q=g,examples=ex,order=order,maps=maps,novel=g not in target,unseen=g not in actions)
    return dict(blocks=blocks,tasks=tasks,goals=sorted(target),
          sources={p.name:sha(p)for p in sources()},support={g:u for choices in by.values()for g,u in choices.items()})
def practice(doc):
    data={v:[]for v in MODES}
    for j,b in enumerate(doc['blocks']):
        skill=b['macro']
        for i,g in enumerate(b['goals']):
            for r in range(6):
                order=b['order'][r:]+b['order'][:r]
                for v in MODES:
                    mapping=LETTERS
                    if v=='U':mapping=b['maps'][b['perm'][i]]
                    if v=='P':mapping=b['maps'][b['perm'][(i+b['offsets'][r])%6]]
                    pairs=memory(b['examples'],mapping,order) if v!='D'else []
                    data[v].append(dict(group=j,skill=skill,q=g,mem=pairs,y=mapping[skill],mapping=mapping))
    return data
def margins(U,P):
    assert len(U)==len(P)and all((q['q'],q['skill'],q['group'])==(z['q'],z['skill'],z['group'])for q,z in zip(U,P))
    for key in (lambda a:a['q'],lambda a:(a['group'],a['y']),lambda a:json.dumps(a['mem'])):
        assert Counter(map(key,U))==Counter(map(key,P))
    for L,n in [(U,1),(P,6)]:
        assert len({render(x['q'],x['mem'])for x in L})==len(L)
        answers=defaultdict(set)
        for a in L:
            answers[a['q']].add(a['y'])
            assert a['mapping'][a['skill']]==a['y']
        assert all(len(v)==n for v in answers.values())
def training(doc,v):
    data=practice(doc)
    margins(data['U'],data['P'])
    return [(render(r['q'],r['mem']),LETTERS.index(r['y']))for r in data[v]]
def test(doc):
    prompts={};rows={}
    for u,t in doc['tasks'].items():
        g=t['q'];ord_=t['order'];ex=t['examples']
        group={'D':[],'M':memory(ex,LETTERS,ord_)}
        for j,m in enumerate(t['maps']):
            for n in (1,3,6):group[str(n)+str(j)]=memory(ex,m,ord_[:n])
        ix={}
        for label,side in group.items():
            text=render(g,side);code=ghash('478|'+text)
            assert prompts.setdefault(code,text)==text
            ix[label]=code
        rows[u]=ix
    assert len(rows)==667 and all(len(v)==20 for v in rows.values())
    return sorted(prompts.items()),rows
def load():
    doc=read(DOC)
    assert doc['sources']=={p.name:sha(p)for p in sources()}
    return doc
def batches(k,n):
    assert k in SEEDS and n%12==0
    ix=shuffled(range(n),'train|'+str(k))
    return [ix[j:j+12]for j in range(0,n,12)]
def run():
    from board466 import tok
    from sql_write import show
    tr=tok('olmo7');doc=material();data=practice(doc)
    margins(data['U'],data['P'])
    a=data['P'].copy()
    a[0]=dict(a[0],mem=[])
    try:margins(data['U'],a)
    except AssertionError:pass
    else:raise AssertionError('broken marginal accepted')
    z=tr(list(LETTERS),add_special_tokens=False).input_ids
    assert all(len(i)==1 for i in z)
    sizes={}
    for v,entries in data.items():
        q=[show(tr,render(a['q'],a['mem']))for a in entries]
        x=tr(q,add_special_tokens=False).input_ids
        y=tr([p+a['y']for p,a in zip(q,entries)],add_special_tokens=False).input_ids
        assert all(b+z[LETTERS.index(a['y'])]==c for a,b,c in zip(entries,x,y))
        sizes[v]=list(map(len,x))
        print('program',v,len(entries),sum(sizes[v]),max(sizes[v]),dict(Counter(a['y']for a in entries)),flush=True)
    assert sizes['U']==sizes['P']==sizes['M']
    req,table=test(doc)
    x=tr([show(tr,q)for k,q in req],add_special_tokens=False).input_ids
    assert max(map(len,x))<512
    print('contexts',len(req),sum(map(len,x)),max(map(len,x)),sum(t['novel']for t in doc['tasks'].values()),
          sum(t['unseen']for t in doc['tasks'].values()))
    print('ready',write(DOC,doc))
if __name__=='__main__':
    os.umask(0o077);run()
