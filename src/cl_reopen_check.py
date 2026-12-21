"""Export only the current normal log and verify every example against all private programs."""
from cl_reopen import *
from cl_alias import incoming,history,people,HIST,POOL,testset,plain,ACTIONS,topics
import json,re,itertools
def parse(x):
    first,s,a,*rest=x.split('\n')
    assert a=='Assignments:' and s.startswith('Service: ')
    g=int(s.split()[-1]);question=rest[-2];mode=rest[-1]
    assert question.startswith('Request: ')and mode in ('Mode: live. Handler:','Mode: review. Handler:')
    content=rest[:-2]
    board={}if content==['(none)']else {r[0]:ACTIONS.index(r[-1])for r in content}
    if board:
        assert len(board)==len(content)==4 and all(re.fullmatch(r'[D-S] -> [ABC]',u)for u in content)
    return g,question[9:],mode.startswith('Mode: live'),board
def current(s):
    logs=[]
    for h in HIST:
        new=incoming(s,h,'other')
        complete=history(s,h,'other')
        row,=[x for x in csv.DictReader(open(POOL/'proof.csv')) if int(x['seed'])==s and int(x['h'])==h and x['k']=='other']
        assert fp(complete)==row['fp']
        assert [a for i,a in enumerate(complete)if i%32<16]==new
        log={}
        for x,y,_,role,tag in new:
            if role!='live'or tag!='blank':continue
            g,en,live,board=parse(x)
            assert live and not board and g in (2,3) and log.setdefault((g,en),y)==y
        assert len(log)==768
        logs.append([dict(g=i,en=en,y=y)for(i,en),y in log.items()])
    assert all(q==logs[0]for q in logs)
    textset={q['en']for q in logs[0]}
    assert len(textset)==768
    for part in ('learn','dev','test'):assert textset.isdisjoint(t['en']for t in people(s,part))
    return logs[0]
def inspect(s):
    log=current(s);plainlog={(x['g'],x['en']):x['y']for x in log}
    f=logpath(s)
    if f.exists():assert log==load(f)
    else:f.write_text(json.dumps(log,ensure_ascii=False,indent=1)+'\n')
    canonical=None;usual=None
    for k in TYPES:
        played=rows(s,k)
        assert len(played)==STEPS[-1]*NB
        index={};skeleton=[];answers=[];future=Counter()
        for pos,(x,y,j,role,tag)in enumerate(played):
            g,en,live,board=parse(x)
            assert index.setdefault(j,(g,en))==(g,en)
            assert live==(role=='live')
            default=plainlog[g,en]
            for key in names(g):
                want=board.get(key,default)if live else default
                assert want==y
            if tag=='practice':
                if k in ('nondefault','uniform','agreement'):
                    assert set(board)==set(names(g))and set(board.values())=={y}
                if k=='unrelated':assert set(board)==set(names(g^1))
                if k=='nondefault':assert y!=default
                if k in ('agreement','unrelated','plain'):assert y==default
            if k=='plain':assert not board and live
            answers.append(y)
            skeleton.append((g,en,j,tag))
            future[(j,tag,pos//(64*NB))]+=1
        assert len(index)==256 and len(set(index.values()))==256
        assert Counter(g for g,en in index.values())=={2:128,3:128}
        assert len(future)==8192 and set(future.values())=={1}
        if canonical is None:canonical=skeleton
        assert canonical==skeleton
        if k in ('agreement','unrelated','plain'):
            if usual is None:usual=answers
            assert answers==usual
        print('checked',s,k,fp(played),flush=True)
        yield dict(seed=s,arm=k,file=sha(f),train=fp(played),outputs=fp(answers),skeleton=fp(skeleton),rows=len(played))
if __name__=='__main__':
    PLAN.mkdir(parents=True,exist_ok=True)
    proofs=[d for s in SEEDS for d in inspect(s)]
    with MANIFEST.open('w')as f:
        w=csv.DictWriter(f,fieldnames=list(proofs[0]));w.writeheader();w.writerows(proofs)
    print('verified',sha(MANIFEST))
