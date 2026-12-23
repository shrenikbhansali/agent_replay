"""Relative channel orders in a small history graph. No profile IDs are given as numbers."""
from pathlib import Path
import itertools
from collections import Counter,deque
import prose1071 as d
from prose1071 import hx,ROOT,service as e
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1084_pre.md"
N=tuple(range(4))
EDGES=tuple(itertools.product(N,N))
ROWS=tuple(itertools.product(N,N,(0,1)))
D=frozenset((i,j) for i,j in EDGES if i//2==j//2)
ALL=frozenset(EDGES)
A=("Atlas","Beacon","Linden","North")
B=("Orion","Reed","Delta","Summit")
ARMS=("Separate",)+tuple(k+str(t) for k in ("Link","Cover","Full","N1w","N4w","N16w","N64w") for t in (0,1))
def bit(w,i):
    assert w in (0,1) and i in N
    return (i%2)^(w*(i//2))
def flip(w,i,j):
    return bit(w,i)^bit(w,j)
def bridge(w):
    a,b=[i for i in N if bit(w,i)==1]
    return D-{(a,a),(b,b)}|{(a,b),(b,a)}
COMMON=tuple(sorted(ALL-D-bridge(0)-bridge(1)))
def fit(a):
    if a=="Separate":return a,0
    assert a in ARMS
    return a[:-1],int(a[-1])
def edges(mode,w,rank,n):
    if mode=="Separate":return D
    if mode=="Full":return ALL
    link=bridge(w)
    k=0 if mode=="Link" else n//2 if mode=="Cover" else int(mode[1:-1])
    assert 0<=k<n
    return (ALL-link) if rank<k else link
def schedule(mode,w,rank,n):
    supported=edges(mode,w,rank,n)
    assert len(supported) in (8,16)
    scale=16//len(supported)
    ys=[scale*int((i,j) in supported and flip(w,i,j)==k) for i,j,k in ROWS]
    assert sum(ys)==16
    margins=Counter();other=Counter()
    for amount,(i,j,k) in zip(ys,ROWS,strict=True):
        margins[i,k]+=amount;other[j]+=amount
    assert len(margins)==8 and set(margins.values())=={2}
    assert len(other)==4 and set(other.values())=={4}
    return ys
def solutions(signs):
    return [list(q) for q in itertools.product((0,1),repeat=8)
        if all((q[i]^q[4+j])==v for (i,j),v in signs.items())]
def dist(edges,i,j):
    todo=deque([(i,0)]);seen=set()
    graph={v:set() for v in range(8)}
    for x,y in edges:graph[x].add(4+y);graph[4+y].add(x)
    while todo:
        u,r=todo.popleft()
        if u in seen:continue
        if u==4+j:return r
        seen.add(u)
        todo.extend((v,r+1) for v in graph[u])
    return None
def theorem():
    assert COMMON==((0,2),(0,3),(2,0),(3,0))
    assert schedule("Separate",0,0,99)==schedule("Separate",1,0,99)
    for w in (0,1):
        h=bridge(w)
        assert len(h-D)==len(D-h)==2 and len(h&D)==6
        assert sorted(Counter(i for i,j in h).values())==[2]*4
        assert sorted(Counter(j for i,j in h).values())==[2]*4
        for g in (D,h,ALL):
            sols=solutions({(i,j):flip(w,i,j) for i,j in g})
            assert len(sols)==(4 if g==D else 2)
            for i,j in EDGES:
                labels={v[i]^v[j+4] for v in sols}
                assert (len(labels)==1)==(dist(g,i,j) is not None)
                if (i,j) in COMMON:
                    assert dist(g,i,j)==(None if g==D else 3 if g==h else 1)
                    assert flip(w,i,j)!=flip(1-w,i,j)
                if len(labels)==1:assert labels=={flip(w,i,j)}
        for typ in ("Separate","Link","Cover","Full","N1w","N4w","N16w","N64w"):
            for r in (0,1,50,99):schedule(typ,w,r,100)
def names(s):
    def arrange(role,pool):
        return sorted(pool,key=lambda t:hx(["1084",role,s,t]))
    return arrange("earlier",A),arrange("current",B)
def prompt(titles,i,j,prior,user):
    title,syntax=d.DESIGN["Swatch"]
    return (title+" Use Swatch followed by one JSON object. "+syntax+
          " Each client consistently uses either red, green, blue or blue, green, red as its channel order."+
          " Keep the color from the earlier request and change the size as requested. Return only the tool call."+
          "\n\nEarlier client: "+titles[0][i]+"\nEarlier call: "+d.form("Swatch",prior)+
          "\n\nUser: "+user+"\n\nCurrent client: "+titles[1][j])
def extract(user):
    values=[]
    for tmpl in d.EDITS["Swatch"]:
        a,z=tmpl.split("{}")
        if user.startswith(a) and user.endswith(z):
            size=int(user[len(a):-len(z)])
            assert tmpl.format(size)==user
            values.append(size)
    assert len(values)==1
    return values[0]
def convert(previous,side,sign):
    assert sign in (0,1)
    return dict(channels=previous["channels"][::1-2*sign],side=side)
def label(x,y):
    assert e.valid("Swatch",x) and e.valid("Swatch",y)
    assert x["channels"][0]!=x["channels"][2]
    assert x["side"]!=y["side"]
    r=int(x["channels"]!=y["channels"])
    assert convert(x,y["side"],r)==y
    return r
if __name__=="__main__":
    theorem()
    print(COMMON,sorted(bridge(0)),sorted(bridge(1)),names("107301"))
