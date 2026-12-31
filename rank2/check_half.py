"""Independent check of a compact GPQA half-credit ordinal certificate.

'verify STORE [FILE]' uses only Python's standard library. 'export' also
checks independent enumeration against the campaign code on Slurm.
"""
import json
from hashlib import sha256
import os
from pathlib import Path
import sys
from itertools import product
from math import factorial

if __package__:
    from rank2 import verify_gpqa as gp
else:
    import verify_gpqa as gp


DEFAULT=Path(__file__).resolve().parent/"evidence/half_certificate.json"
N=13


def encode(o):
    return (json.dumps(o,separators=(",",":"),sort_keys=True,allow_nan=False)+"\n").encode()


def sha(file):
    return sha256(file.read_bytes()).hexdigest()


def supports(store):
    entries,target=gp.public_panel(store)
    gp.tables(entries,target)
    rows=[]
    for labels,pairs,cols in entries:
        good,_,_,options=gp.alternatives(labels,pairs)
        row={tuple(sum(1+int(c[i]>c[h])-int(c[i]<c[h]) for i,h in zip(good,bad,strict=True))
                   for c in cols) for bad in options}
        rows.append(tuple(sorted(row)))
    return sorted(rows)


def upper(rows):
    # Optimize over the two possible parities of the last gap at each prefix.
    state={0:0}
    for row in rows:
        next_state={}
        for previous,old in state.items():
            for v in row:
                h=(previous+v[12]-v[1])%2
                val=old+v[3]-v[1]
                next_state[h]=max(val,next_state.get(h,val))
        state=next_state
    assert state[0]==279 and state.get(1,0)<=278
    return max(z-(11 if h else 12) for h,z in state.items())


def coverage(allowed,goal):
    """All possible prefixes via a worst-case greedy recurrence on subsets."""
    spans=[sorted(s) for s in allowed]
    assert all(len(s)>0 for s in spans) and len(spans)==12
    k=1<<len(spans)
    worst=[goal-1]*k
    for mask in range(1,k):
        for j,t in enumerate(spans):
            if mask&(1<<j):
                x=worst[mask^(1<<j)]
                h=next((v for v in t if v>x),None)
                assert h is not None,"prefix lacks an extension"
                worst[mask]=max(worst[mask],h)
    return worst[-1]


def leader(rows,j,entry,goal):
    # Each sorted row has one base ordinal, or a pair of alternatives.
    # Negative second codes represent a reserve for a two-unit move.
    assert len(entry)==len(rows)==512
    initial=[0]*N
    supplies=[0]*N
    flexible=[]
    def diff(v):
        return [v[j]-q for q in v]
    for row,pair in zip(rows,entry,strict=True):
        assert len(pair)==2 and all(type(z) is int for z in pair)
        a,b=pair
        assert 0<=a<len(row) and -len(row)<=b<len(row)
        d=diff(row[a])
        if b<0:
            h=diff(row[-b-1])
            step=[x-y for x,y in zip(d,h)]
            assert sorted(step)==[0]*(N-1)+[2]
            supplies[step.index(2)]+=1
        elif b!=a:
            flexible.append((d,diff(row[b])))
            continue
        initial=[x+y for x,y in zip(initial,d)]
    assert len(flexible)==(10 if j==3 else 0)
    seen=set()
    axis=[a for a in range(N) if a!=j]
    common={(a,h):None for a in axis for h in (0,1)}
    for alternative in product(*flexible):
        t=[sum(col) for col in zip(initial,*alternative)]
        key=tuple(t[a]%2 for a in axis)
        assert key not in seen
        seen.add(key)
        for a,h in zip(axis,key):
            options=set(range(t[a]-2*supplies[a],t[a]+1,2))
            prior=common[a,h]
            common[a,h]=options if prior is None else prior&options
    # Independent parity choices and, within them, a product subset of
    # independently attainable integer gaps. A failed check is inconclusive.
    assert len(seen)==len(list(product(*(set(col) for col in zip(*seen)))))
    allowed=[set().union(*(common[a,h] or set() for h in (0,1))) for a in axis]
    end=coverage(allowed,goal)
    return dict(patterns=len(seen),states=2**12,max_needed=end)


def verify(rows,certificate):
    assert __debug__ and len(rows)==512 and sum(map(len,rows))==5837
    assert certificate["inputs"]==sha256(encode(rows)).hexdigest()
    limits=upper(rows)
    assert limits==267
    assert set(certificate)=={"inputs","ordinals"} and len(certificate["ordinals"])==N
    leaders=[leader(rows,j,entry,limits) for j,entry in enumerate(certificate["ordinals"])]
    return dict(upper=limits,lower=limits,den=5120,orders=factorial(N),leaders=leaders)


def export():
    import champion
    root=Path(__file__).resolve().parents[1]
    store=root/".bench/oral/ppe"
    b=root/".bench/rank2"
    f=root/"rank2/evidence/half_lead.json"
    record=json.loads(f.read_bytes())
    origin=b/record["job"]/"half_lead.private.json"
    assert sha(origin)==record["witness_sha256"] and record["verified"]
    rows=supports(store)
    _,task=champion.problem(store,"gpqa","half")
    import numpy as np
    other=sorted(tuple(sorted(set(map(tuple,z.tolist())))) for z in np.split(task["p"],task["start"][1:]))
    assert rows==other
    digest=sha256(encode(rows)).hexdigest()
    assert record["inputs"]["support_sha256"]==digest
    certificate=dict(inputs=digest,ordinals=[])
    for item in json.loads(origin.read_bytes())["leaders"]:
        codes=[]
        for p,d in zip(item["palette"],item["double"],strict=True):
            assert 1<=len(p)<=2 and (len(p)==1 or d==-1)
            codes.append([p[0],p[-1] if d<0 else -d-1])
        certificate["ordinals"].append(codes)
    target=Path(os.environ["RANK_PRIVATE"])
    path=target/DEFAULT.name
    with path.open("xb") as fp:
        fp.write(encode(certificate))
    recovered=json.loads(path.read_bytes(),object_pairs_hook=gp.distinct)
    answer=verify(rows,recovered)
    tests=0
    for k in range(13):
        r=recovered["ordinals"][k]
        temp=r[0]
        r[0]=[-1,1]
        try:
            leader(rows,k,r,267)
        except AssertionError:
            tests+=1
        else:
            raise ValueError("corrupt witness accepted")
        r[0]=temp
    assert tests==13
    report=dict(job=os.environ["SLURM_JOB_ID"],code=sha(Path(__file__)),certificate=sha(path),
                record=sha(f),negative=tests,**answer)
    with (target/"check_half.json").open("xb") as fp:
        fp.write(encode(report))
    print("PASS",answer["orders"],answer["lower"],tests,sha(path))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    if sys.argv[1:] == ["export"]:
        export()
    else:
        assert sys.argv[1]=="verify" and len(sys.argv) in (3,4)
        dest=Path(sys.argv[3]) if len(sys.argv)==4 else DEFAULT
        proof=json.loads(dest.read_bytes(),object_pairs_hook=gp.distinct)
        print(json.dumps(verify(supports(Path(sys.argv[2])),proof),indent=2))
