"""Freeze old-output duplicates for practice and documentation counterfactuals for evaluation."""
from pathlib import Path
import random,itertools,datetime as dt,sys,os,collections
import prose1071 as p
from prose1071 import service as s,w,ROOT,hx,sha,OUT,FIELD,OPERATIONS,FORMS
HERE=Path(__file__).resolve()
def rng(*parts):return random.Random(int(hx(["1071",*parts]),16))
def create():
    groups={"practice":[],"test":[]}
    dates={r[0] for r in w.checked()}
    daily=[(f"{y}-{a:02}-{b:02}",f"{y}-{b:02}-{a:02}") for y in range(2001,2026)
           for a,b in itertools.combinations(range(1,13),2)]
    daily=[q for q in daily if set(q)<=dates]
    assert len(daily)>=100
    rng("date").shuffle(daily)
    pairs=set();all_objects=set()
    for name in groups:
        training=name=="practice"
        for op in OPERATIONS[:2] if training else OPERATIONS:
            for j in range(256 if training else 100):
                key=hx(["1071case",name,op,j])[:16]
                r=rng(key)
                if op=="Window":
                    lo=(600 if training else 17600)+34*j+r.randrange(2,9);hi=lo+r.randrange(4,20)
                    pair=[[lo,hi],[lo,hi+1]]
                    assert hi+2<35062
                    assert all(1930<=int(wrow[:4])<=(1958 if training else 1999)
                       for wrow in [rows[lo][0],rows[hi+2][0]])
                    if not training:assert rows[lo][0]>="1970-01-01"
                elif op=="Swatch":
                    rgb=r.sample(range(256),3);pair=[rgb,list(reversed(rgb))]
                elif op=="Daily":pair=list(daily[j])
                else:
                    day=(dt.date(2020,1,1)+dt.timedelta(days=11*j+r.randrange(5))).isoformat()
                    a=r.randint(1,12);pair=[[day,a],[day,-a]]
                r.shuffle(pair)
                unique=hx([op,sorted(pair)])
                assert unique not in pairs;pairs.add(unique)
                for t in pair:
                    item=hx([op,t]);assert item not in all_objects;all_objects.add(item)
                if op=="UTC":
                    minutes=r.sample(range(60),2)
                    displays=[f"{r.randrange(24):02}:{v:02}" for v in minutes]
                else:displays=r.sample(FORMS if op!="Swatch" else [16,24,32,40,48,56,64,72,80,88,96,104,112,120,128],3 if training else 2)
                old,*edits=displays
                users=[r.choice(p.EDITS[op]).format(v) for v in edits]
                x=dict(key=key,op=op,objects=pair,old=old,edits=edits,users=users)
                if training:
                    # One attempt per distinct request. The two prior calls have equal outcomes.
                    oldbit=int(hx(["1071prior",key]),16)%2
                    x.update(prev=[oldbit,1-oldbit],curr=[int(hx(["1071current",key,t]),16)%2 for t in range(2)])
                groups[name].append(x)
        groups[name].sort(key=lambda x:hx(["1071queue",name,x["key"]]))
    return groups
def check_valid():
    assert not s.valid("UTC",dict(offset=1.2,day="2024-01-02",clock="12:05"))
    assert not s.valid("UTC",dict(offset=True,day="2024-01-02",clock="12:05"))
    assert not s.valid("UTC",dict(offset=0,day="2023-02-29",clock="12:05"))
    assert not s.valid("UTC",dict(offset=13,day="2024-01-02",clock="12:05"))
    assert not s.valid("UTC",dict(offset=3,day="2024-01-02",clock="24:19"))
    assert not s.valid("Daily",dict(date="29/03/2023",format="csv"))
    assert not s.valid("Daily",dict(date="11/09/2021",format="file"))
    assert not s.valid("Swatch",dict(side=1.2,channels=[1,2,3]))
    assert not s.valid("Swatch",dict(side=4,channels=[1,2,True]))
    assert not s.valid("Swatch",dict(side=4,channels=[1,2,300]))
    assert not s.valid("Window",dict(start=12,stop=1000,format="json"))
    assert not s.valid("Window",dict(start=1,stop="2",format="json"))
    assert not s.valid("Window",dict(start=1,stop=3,format="json",path="file"))
    assert not s.valid("Window",dict(start=3,stop=3,format="json"))
def generate():
    global rows
    rows=w.checked();check_valid()
    groups=create()
    run,config,db=s.build()
    refs={};images={};actual=set();used={};observations={}
    def launch(op,k,a):
        name=s.key(op,k,a)
        if name not in refs:refs[name]=run(op,k,a)
        assert refs[name]["nonempty"]
        return refs[name]
    for k,g in groups.items():
        for x in g:
            op=x["op"];key=x["key"]
            assert key not in actual;actual.add(key)
            assert len(x["objects"])==2
            assert len(set([x["old"],*x["edits"]]))==1+len(x["edits"])
            literal={}
            for world in range(2 if k=="test" else 1):
                for r in (0,1):
                    v=p.unpack(x,world,r)
                    prev=launch(op,r,v)
                    literal[world,r]=v
                    assert images.setdefault(prev["sha"],(key,world,-1))==(key,world,-1)
                    assert used.setdefault((key,world,-1),prev["sha"])==prev["sha"]
                    for t in range(len(x["edits"])):
                        for c in (0,1):
                            new=p.unpack(x,world,c,t)
                            receipt=launch(op,c,new)
                            assert prev["object"]==receipt["object"] and receipt["display"]!=prev["display"]
                            assert images.setdefault(receipt["sha"],(key,world,t))==(key,world,t)
                            assert used.setdefault((key,world,t),receipt["sha"])==receipt["sha"]
                            alternative=launch(op,c,p.copy(x,world,r,t))
                            assert (c==r)==(alternative["sha"]==receipt["sha"])==(alternative["object"]==receipt["object"])
                            assert observations.setdefault(alternative["sha"],key)==key
            if k=="test":
                matches=[]
                for r in (0,1):
                    if literal[0,r]==literal[1,1-r]:matches.append(r)
                assert len(matches)==(1 if op=="Window" else 2)
                x["shared"]=matches
                for prev in matches:
                    for c in (0,1):
                        assert p.unpack(x,0,c,0)!=p.unpack(x,1,c,0)
                        assert p.unpack(x,0,prev)==p.unpack(x,1,1-prev)
                        assert used[key,0,0]!=used[key,1,0]
    assert all(y not in images or images[y][0]==key for y,key in observations.items())
    panels={};seen=set()
    for name in ("practice","test","word"):
        seq=p.sequence(groups,name)
        prompts=[p.prompt(*t) for t in seq]
        assert len(prompts)==len(set(prompts))==(1024 if name=="practice" else 3200)
        assert not seen&set(prompts)
        seen.update(prompts)
        occurrences=collections.Counter((t[0]["op"],t[3],t[4]) for t in seq)
        cells={op:[occurrences[op,c,r] for c,r in p.PROFILES] for op in OPERATIONS}
        table=[(p.logged(*t),p.intended(*t),p.stale(*t)) for t in seq]
        for t,(old,new,copy) in zip(seq,table):
            assert refs[old]["object"]==refs[new]["object"]
            assert (refs[new]["sha"]==refs[copy]["sha"])==(t[3]==t[4])
        if name=="practice":
            old=[refs[k]["sha"] for k,_,_ in table]
            assert len(set(old))==512 and all(old[i]==old[i+1] for i in range(0,len(old),2))
            assert all(t[0]["op"] in OPERATIONS[:2] for t in seq)
        panels[name]=dict(count=len(seq),prompts=hx(prompts),targets=hx([p.truth(*t) for t in seq]),
               answers=hx([v for _,v,_ in table]),old=hx([v for v,_,_ in table]),cells=cells)
        print(name,len(seq),cells,flush=True)
    db.close()
    return dict(job=os.environ["SLURM_JOB_ID"],pins=p.pins(),build=w.pins([HERE]),groups=groups,config=config,
                panels=panels,records=refs)
def main(mode):
    data=generate()
    if mode=="freeze":
        OUT.parent.mkdir(exist_ok=True)
        w.obj(OUT,data)
    else:
        assert mode=="review"
        assert data["job"]!=w.load(OUT)["job"]
        data["job"]=w.load(OUT)["job"]
    assert p.checked()==data
    print("distinct bounded transactions",len(data["records"]),"file",sha(OUT),flush=True)
if __name__=="__main__":main(*sys.argv[1:])
