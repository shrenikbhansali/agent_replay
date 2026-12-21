"""Vary what is paired at which step, with the same tokens in each minibatch."""
from cl_consolidate_score import *
from cl_delta_report import DEST
CYCLES=8
SPAN=N//CYCLES
PLACED=tuple(f'at{i}'for i in range(CYCLES))
MATCHED=(*PLACED,'spread','quota')
KIND=(*MATCHED,'always','never')
assert SPAN==128

@lru_cache(None)
def make(s):
    facts=defaultdict(list)
    group={}
    starts={}
    for items in episodes(s):
        cur,past,doc=identify(items)
        g=doc[0][0]
        for q in cur:
            if q not in group:group[q]=g
            assert group[q]==g
            assert starts.setdefault(q,(cur[q],past[q]))==(cur[q],past[q])
            facts[q].append(doc)
    assert len(group)==256 and all(len(a)==16 for a in facts.values())
    registry=defaultdict(list)
    for q,g in group.items():registry[g].append(q)
    rng=roll('binding version',s)
    gates=[]
    for style in (0,1):
        for g,keys in sorted(registry.items()):
            arr=shuffle(rng,sorted(keys))
            for j in range(0,len(arr),4):
                pool=arr[j:j+4]
                word={starts[e][0]for e in pool}
                # The answer in every eligible stored report has a unique subject.
                series=[]
                for q in pool:
                    c,start=starts[q]
                    options=[d for d in facts[q]if {v for _,_,v in d}&word=={c}]
                    assert options
                    true=rng.choice(options)
                    others=[d for h in keys for d in facts[h]if not {v for _,_,v in d}&word]
                    archive=rng.choice(others)
                    distract=rng.sample([v for v in dict.fromkeys(others)if v!=archive],CYCLES)
                    series.append(dict(q=q,style=style,current=c,archive=start,own=true,old=archive,other=distract))
                off=rng.randrange(1,4)
                for a,b in enumerate(series):b['neighbor']=series[(a+off)%4]['own']
                gates.append(series)
    assert len(gates)==SPAN
    rng.shuffle(gates)
    def matched_time():
        v=shuffle(rng,list(range(SPAN)))
        return {i:j//16 for j,i in enumerate(v)}
    trend=matched_time();uniform=matched_time()
    schedule=[]
    for c in range(CYCLES):
        hit=shuffle(rng,[i for i in range(SPAN)if trend[i]==c])
        other=shuffle(rng,[i for i in range(SPAN)if trend[i]!=c])
        for t in range(SPAN):
            j=hit.pop()if t%8==3 else other.pop()
            schedule.append(dict(group=j,cycle=c,spread=trend[j]==c,quota=uniform[j]==c,
                order=shuffle(rng,range(B))))
        assert not hit and not other
    return gates,schedule
def keep(k,entry):
    if k=='always':return True
    if k=='never':return False
    if k in PLACED:return int(k[-1])==entry['cycle']
    assert k in ('quota','spread')
    return entry[k]
@lru_cache(None)
def alternatives(s):
    gates,order=make(s)
    result=[]
    for event in order:
        g=event['group'];cycle=event['cycle']
        pair=[]
        for t in gates[g]:
            options=[
                ((), 'current',t['current']),
                (t['other'][cycle], 'current',t['current']),
                (None, 'current',t['current']),
                (t['old'], 'archive',t['archive']),
                ((), 'archive',t['archive'])]
            for card,role,y in options:
                pair.append(tuple((prompt(t['q'],role,t[c] if card is None else card,t['style']),y) for c in ('neighbor','own')))
        result.append(tuple(permute(pair,event['order'])))
    return result
def history(s,k):
    return [e[int(keep(k,g))]for g,block in zip(make(s)[1],alternatives(s),strict=True)for e in block]
def exposure(s,k):
    flags=defaultdict(list)
    for j,(entry,block) in enumerate(zip(make(s)[1],alternatives(s),strict=True)):
        if keep(k,entry):
            for x in make(s)[0][entry['group']]:flags[x['q']].append(j)
    return {q:flags[q]for group in make(s)[0]for x in group for q in [x['q']]}
def horizon(s):
    return [x for x in tests(s)if x['style']=='familiar' and x['view']=='edited']
def measure_path(s,ans):
    return [int(norm(x)==norm(y['y']))for x,y in zip(ans,horizon(s),strict=True)]
def loc(m,s,k):
    path,=ROOT.glob(f'runs/pairtime_{m}_{s}_{k}_*/complete.json')
    return path.parent
def checkfile(s):return DEST/f'pairtime_check/{s}.json'

