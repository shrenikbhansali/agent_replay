"""Compare the ordering of a fixed log where several clients face the same options."""
import cl_travel as original
from cl_travel import *
PROOF=POOLDIR/'shared_hashes.csv'
SCHEDULES=('joint','shuffle')
@lru_cache(None)
def cases(s,mode):
    users=register(s)['new'if mode=='enroll'else 'old']
    templates=[x for x in original.cases(s,mode)if x[0]==users[0]]
    assert len(templates)==384
    result=[]
    for client in users:
        for u,d,kind,q,b in templates:
            assert q.count('\nTraveler: '+u+'\n')==1
            x=q.replace('\nTraveler: '+u+'\n','\nTraveler: '+client+'\n')
            result.append((client,d,kind,x,b))
    return result
def episodes(s,h,mode,schedule):
    assert schedule in SCHEDULES
    rules=policy(s,h)
    raw=[(x,booking(b,rules[u,d]),u,d,t) for u,d,t,x,b in cases(s,mode)]
    stage=mode if mode in ('learn','enroll')else 'returning'
    result=[]
    for i in range(REPETITIONS):
        if schedule=='shuffle':
            v=raw.copy()
            seeded('shuffle',s,stage,i).shuffle(v)
            result.extend(v)
        else:
            sets=[]
            for j,d in enumerate(DOMAIN):
                menus=[[raw[user*384+j*192+t] for user in range(8)]for t in range(192)]
                assert all(len(set(x[0].split('\nSearch: ')[1]for x in group))==1 for group in menus)
                assert all(x[3]==d for group in menus for x in group)
                seeded('same choice',s,stage,d,i).shuffle(menus)
                sets.append(menus)
            for left,right in zip(*sets):result.extend(left+right)
    return result
def training(s,h,k,schedule):
    assert k in TAGS
    if k=='warm':return episodes(s,h,'learn',schedule)
    new=episodes(s,h,'enroll',schedule)
    if k=='alone':return new
    old=episodes(s,h,'learn'if k=='replay'else k,schedule)
    return [row for i in range(0,N*TOTAL,TOTAL)for row in new[i:i+TOTAL]+old[i:i+TOTAL]]
def runlabel(m,s,h,k,schedule):return f'sharedmenu_{m}_{s}_{h}_{k}_{schedule}'
def locate(m,s,h,k,schedule):
    f,=ROOT.glob(f'runs/{runlabel(m,s,h,k,schedule)}_*/complete.json')
    return f.parent
def proof(s,h,k,schedule):
    a,=[t for t in csv.DictReader(open(PROOF))if (int(t['seed']),int(t['history']),t['arm'],t['schedule'])==(s,h,k,schedule)]
    return a
