"""Align two alphabetically rendered tool menus. No dataset or model imports.
Input observations contain a historical call and a new *prediction* for the same request.
"""
import re,itertools,difflib,math,collections,json
from functools import lru_cache

MODES=("Structure","Lexical","Values","Both")

def parse(text):
    head,*lines=text.splitlines()
    assert head=="Available methods (? marks optional fields):"
    assert sorted(lines)==lines
    d={}
    for line in lines:
        name,fields,desc=re.fullmatch(r"([^\s(]+\.[^\s(]+)\(([^)]*)\) — (.+)",line).groups()
        assert name not in d
        keys=fields.split(", ") if fields else []
        edge={k.rstrip("?"):1 if k.endswith("?") else 2 for k in keys}
        assert len(edge)==len(keys) and all(edge)
        d[name]=dict(fields=edge,desc=desc)
    return d

def domain(name):
    return name.split(".")[0]

def words(s):
    return re.sub(r"([a-z0-9])([A-Z])",r"\1 \2",s).replace("_"," ").lower()

@lru_cache(None)
def sim(a,b):
    a,b=words(a),words(b)
    ta,tb=[set(re.findall("[a-z0-9]+",s)) for s in (a,b)]
    iou=len(ta&tb)/max(1,len(ta|tb))
    match=difflib.SequenceMatcher(None,a.replace(" ",""),b.replace(" ",""),autojunk=False).ratio()
    return (iou+match)/2

def ident(s):
    return s.split(".",1)[-1]

def buckets(menu,names):
    names=list(names)
    keys=sorted({key for m in names for key in menu[m]["fields"]})
    d=collections.defaultdict(list)
    for key in keys:
        d[tuple(menu[n]["fields"].get(key,0) for n in names)].append(key)
    return dict(d)

def method_signatures(menu,names):
    return [tuple(sorted(menu[n]["fields"].values())) for n in names]

def structures(old,new,d):
    before=sorted(k for k in old if domain(k)==d)
    after=sorted(k for k in new if domain(k)==d)
    assert 0<len(before)==len(after)<=7
    bg=buckets(old,before)
    sig=method_signatures(old,before)
    options=[]
    for dest in itertools.permutations(after):
        if method_signatures(new,dest)!=sig:continue
        ag=buckets(new,dest)
        if {k:len(v) for k,v in bg.items()}!={k:len(v) for k,v in ag.items()}:continue
        groups=[(bg[k],ag[k]) for k in sorted(bg)]
        assert all(len(left)<=8 for left,right in groups)
        options.append((dict(zip(before,dest)),groups))
    if not options:raise ValueError("Incompatible method and field layouts for "+d)
    return options

def orbit(options):
    methods=collections.defaultdict(set)
    keys=collections.defaultdict(set)
    total=0
    for mapping,groups in options:
        for x,y in mapping.items():methods[x].add(y)
        count=1
        for left,right in groups:
            count*=math.factorial(len(left))
            for k in left:keys[k].update(right)
        total+=count
    return dict(maps=total,
             methods={k:sorted(v) for k,v in methods.items()},fields={k:sorted(v) for k,v in keys.items()})

def fingerprint(values):
    d=collections.defaultdict(list)
    for k,v in values.items():
        d[json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)].append(k)
    return d

def utility(old,new,observations,lexical,values):
    methods=collections.Counter()
    fields=collections.Counter()
    if values:
        for before,args,guess,obj in observations:
            assert before in old and set(args)<=set(old[before]["fields"])
            if guess not in new or not isinstance(obj,dict) or domain(before)!=domain(guess):continue
            methods[before,guess]+=1
            left=fingerprint(args);right=fingerprint(obj)
            for val in sorted(set(left)&set(right)):
                for a,b in itertools.product(left[val],right[val]):
                    if b in new[guess]["fields"]:
                        fields[before,guess,a,b]+=1/(len(left[val])*len(right[val]))
    def method(a,b):
        x=(sim(ident(a),ident(b))+sim(old[a]["desc"],new[b]["desc"]))/2 if lexical else 0
        return x+methods[a,b]
    def field(a,b,assignment):
        x=sim(a,b) if lexical else 0
        return x+sum(fields[m,g,a,b] for m,g in assignment.items())
    return method,field

def best_pairs(left,right,fn):
    # Exact small assignments, ties broken by the ordered image of the left list.
    mat={(a,b):fn(a,b) for a in left for b in right}
    val,image=min((-round(sum(mat[a,b] for a,b in zip(left,seq)),12),seq) for seq in itertools.permutations(right))
    return -val,dict(zip(left,image))

def best(options,fn,g):
    results=[]
    for perm,groups in options:
        score=sum(fn(a,b) for a,b in perm.items())
        slots={}
        for before,after in groups:
            n,pairs=best_pairs(before,after,lambda x,y:g(x,y,perm))
            slots.update(pairs);score+=n
        results.append((-round(score,10),sorted(perm.items()),sorted(slots.items())))
    _,pairs,names=min(results)
    return dict(pairs),dict(names)

def solve(previous,current,observations,mode):
    assert mode in MODES
    old=parse(previous);new=parse(current)
    domains=sorted(set(map(domain,old)))
    assert domains==sorted(set(map(domain,new)))
    fn,g=utility(old,new,observations,mode in ("Lexical","Both"),mode in ("Values","Both"))
    match={};counts={}
    for d in domains:
        options=structures(old,new,d)
        counts[d]=orbit(options)
        perm,slots=best(options,fn,g)
        for method,other in perm.items():
            sub={k:slots[k] for k in old[method]["fields"]}
            assert {sub[k]:v for k,v in old[method]["fields"].items()}==new[other]["fields"]
            match[method]=dict(action=other,fields=sub)
    assert set(match)==set(old) and {d["action"] for d in match.values()}==set(new)
    return match,counts

def test():
    header="Available methods (? marks optional fields):\n"
    v1=header+"D.Buy(a, b?, c?) — Buy a product\nD.Find(a) — Look for a product"
    v2=header+"D.Locate(q) — Search inventory\nD.Order(q, x?, z?) — Pay for a product"
    log=[("D.Buy",{"a":"Q","b":"B","c":"C"},"D.Order",{"x":"C","q":"Q","z":"B"})]
    r,k=solve(v1,v2,log,"Values")
    assert r["D.Buy"]["fields"]=={"a":"q","b":"z","c":"x"} and k["D"]["maps"]==2
    assert solve(v1,v2,log,"Structure")[0]["D.Buy"]["fields"]["b"]=="x"
    # Repeated values share one vote.
    f,g=utility(parse(v1),parse(v2),[("D.Buy",{"b":"R","c":"R"},"D.Order",{"x":"R","z":"R"})],False,True)
    assert g("b","z",{"D.Buy":"D.Order"})==.25
    a=header+"D.One(q) — A\nD.Two(z) — B"
    assert solve(a,a,[],"Structure")[1]["D"]["maps"]==2
    assert solve(a,a,[],"Lexical")[0]["D.One"]["action"]=="D.One"
    print("structure, lexicon, repetitions, method and key ambiguity passed")
if __name__=="__main__":test()

