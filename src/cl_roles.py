"""Factor current and archive displays in consolidation. The answer log does not change."""
from cl_consolidate import *
BASE={'MM':'literal','DD':'remove'}
CROSS=tuple(a+b for a,b in product('MDUV','MDU'))
TIME=('quota','first','spread','last')
NEWARMS=tuple(k for k in CROSS if k not in BASE)+TIME

@lru_cache(None)
def donors(s):
    """Find a second distractor group per live sheet, stratified by epoch and relation."""
    data=episodes(s)
    old=observed(s)[0]
    idx=defaultdict(list)
    forbidden=[]
    for i,(c,_,board) in enumerate(old):
        idx[i//L,board[0][0]].append(i)
        other,={b for q,y in data[i]for _,_,b,_ in [parse(q)]if b and b!=board}
        assert set(c.values()).isdisjoint(v[-1]for v in other)
        forbidden.append(set(other))
    mapping={}
    for (e,g),ids in idx.items():
        r=roll('roles donor',s,e,g)
        # Uniformly try cycles independent of the questions, rejecting collisions.
        for t in range(500):
            order=shuffle(r,ids)
            candidate=dict(zip(order,order[1:]+order[:1]))
            if all(forbidden[x].isdisjoint(old[y][2]) for x,y in candidate.items()):break
        else:raise ValueError((s,e,g))
        mapping.update(candidate)
    assert sorted(mapping)==sorted(mapping.values())==list(range(N))
    return mapping

def design(s,k):
    order,quota=schedule(s)
    if k in CROSS:return [k]*N
    assert k in TIME
    return ['MM'if {'quota':i in quota,'first':j<N//8,'spread':j%8==3,'last':j>=7*N//8}[k]else'UU'
            for j,i in enumerate(order)]

def edited(s,k):
    order=schedule(s)[0]
    logs=episodes(s)
    old=observed(s)[0]
    fork=design(s,k)
    mapping=donors(s)
    rows=[]
    for z,i in enumerate(order):
        c,a,b=old[i]
        other=old[mapping[i]][2]
        bank=dict(M=b,D=(),U=other,V=modify(other,[x[-1] for x in b]))
        for text,y in logs[i]:
            q,m,h,w=parse(text)
            if h==b:
                h=bank[fork[z][int(m=='archive')]]
                text=prompt(q,m,h,w)
            rows.append((text,c[q]if m=='current'else a[q]))
    return rows
