"""Compare training logs at fixed caller interventions using exact, previously executed inputs."""
import os,sys,json,re
from collections import Counter
from pathlib import Path
import numpy as np
import arrays1137 as f
import report1066 as base
from arrays1137 import ROOT,SEED,c,st,hx,read,sha,origin,d,receipt,ORDERS
import cxpanel as p
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1145_pre.md"
OLD={1106:c.P/"1106/seven.json",1138:c.P/"1138/five.json"}
METRICS=("exact","pixel","other_pixel","valid")
ALLOWED={1106:("Min","One","Coin"),1138:("E","O","A")}
def convert(text):
    lead,tail=text.split("\n\nPrevious client: ")
    header,tail=tail.split("\nPrevious export: GetMap ")
    raw,tail=tail.split("\n\nUser: ")
    user,now=tail.split("\n\nCurrent client: ")
    parsed=json.loads(raw)
    assert d.valid(parsed)
    headings=[d.heading(i) for i in (0,1)]
    assert header in headings and now in headings
    if header!=now:
        a,b,e,g=parsed["BBOX"]
        parsed["BBOX"]=[b,a,g,e]
    assert d.valid(parsed)
    return lead+"\n\nPrevious client: "+now+"\nPrevious export: "+d.form(parsed)+"\n\nUser: "+user+"\n\nCurrent client: "+now

def sorted_words(text,rule):
    col={"Position":0,"Name":1}[rule]
    # Sort only the two sentences of each declaration, leaving every other byte intact.
    pat=r"Position [12] gives (?:longitude|latitude)\."
    def reorder(pair):
        units=re.findall(pat,pair[0])
        assert len(units)==2
        return " ".join(sorted(units,key=lambda x:x.split()[1+2*col]))
    y,count=re.subn(pat+" "+pat,reorder,text)
    assert count==2 and Counter(y.split())==Counter(text.split())
    return y

def links(task):
    seq=d.sequence(task,"Dual")
    assert len(seq)==1600
    raw=[d.prompt(*v) for v in seq]
    simple=[convert(v) for v in raw]
    ix={text:i for i,text in enumerate(raw)}
    assert len(ix)==1600
    for i,txt in enumerate(simple):
        j=ix[txt];assert j==i//4*4+(0 if i%4<2 else 3)
        v,w=seq[i],seq[j]
        assert v[:3]==w[:3] and w[2]==w[3]
        assert d.intended(*v[:3])==d.intended(*w[:3])
    groups=[[origin.changed(v,"Named",o) for v in seq] for o in ORDERS]
    look={s:(j,i) for j,lst in enumerate(groups) for i,s in enumerate(lst)}
    assert len(look)==6400
    routes={}
    for key in ("Position","Name"):
        idx=[]
        for i in range(1600):
            targets=[look[sorted_words(rows[i],key)] for rows in groups]
            assert all(j==i and t==targets[0][0] for t,j in targets)
            h=targets[0][0];idx.append(h)
            if key=="Position":assert h==0
            else:
                o=ORDERS[h]
                assert (o[0]!=o[1])==(seq[i][2]!=seq[i][3])
                assert all(groups[h][i].count("gives "+word+". Position")==2 for word in ["latitude"])
        routes[key]=idx
    return dict(Dual=hx(raw)),{"Named"+k+"_Dual":hx(v) for k,v in zip(ORDERS,groups)},routes

def vote(tx):
    # Empty transaction means invalid, not a candidate. Stable tie-breaking in recorded order.
    votes=Counter(v for v in tx if v)
    if not votes:return 0,"fail"
    best=max(votes.values())
    winners=[i for i,x in enumerate(tx) if x and votes[x]==best]
    status="tie" if len(set(tx[i] for i in winners))>1 else "unique"
    return winners[0],status

def validated(study,m,a,pins,u,prompts):
    z=st.check(study,m,SEED,a,pins)
    proof=read(c.dest(study,m,SEED,a)/"checked.json")
    assert proof["gpu"]==u["gpu"] and proof["cpu"]==u["cpu"] and z["steps"]==u["steps"]
    assert proof["registration"]==c.pins([receipt.HERE,receipt.DOC])
    folder=c.folder(study,m,SEED,a,proof["gpu"])
    path=folder/"sealed.json";log=folder/("executed_"+proof["cpu"]+".json")
    assert proof["sealed"]==sha(path) and proof["executed"]==z["executed"]==c.pins([log])
    seal=read(path)
    assert seal["job"]==u["gpu"] and seal["steps"]==z["steps"]
    assert seal["details"]==z["details"]
    pins.update(c.pins([path,log]));pins.update(proof["registration"])
    images=read(log)
    assert len(images)==z["calls"] and set(images)=={t for v in z["panels"].values() for t in v["transactions"] if t}
    for k,dm in prompts.items():
        assert z["details"]["tests"][k]["prompts"]==dm
        panel=z["panels"][k];tokens=panel["transactions"]
        assert len(tokens)==1600 and list(map(bool,tokens))==np.ravel(panel["grades"]["valid"]).tolist()
        assert [bool(t and images[t]["foreground"]) for t in tokens]==np.ravel(panel["grades"]["nonempty"]).tolist()
    return z["panels"]

def plain(panels):
    data=panels["Dual"];z=base.features(data,"Dual")
    sub={}
    for key in METRICS:
        raw=np.asarray(data["grades"][key],float).reshape(200,2,4)
        mapped=raw[:,:,[0,0,3,3]]
        sub[key]=raw
        sub[key+"_in"]=mapped
    sub["exact_out"]=np.asarray(data["grades"]["repair"],float).reshape(200,2,4)
    out={}
    for k,v in sub.items():
        out[k]=v.mean((1,2));out[k+"_X"]=v[:,:,[1,2]].mean((1,2))
        out[k+"_M"]=v[:,:,[0,3]].mean((1,2));out[k+"_all"]=v.min((1,2))
    for key in ("exact","pixel","valid"):
        assert np.array_equal(out[key+"_in_all"],z[key+"_allM"])
    assert np.array_equal(z["client_in_all"],out["exact_in_all"])
    assert np.array_equal(z["client_in_X"],out["exact_in_X"])
    assert np.array_equal(z["repair_all"],out["exact_out_all"])
    return out
def language(panels,routes):
    records=[panels["Named"+k+"_Dual"] for k in ORDERS]
    ids=[];support=Counter()
    for tx in zip(*(u["transactions"] for u in records),strict=True):
        loc,kind=vote(tx);support[kind]+=1;ids.append(loc)
    assert len(ids)==1600 and sum(support.values())==1600
    out={}
    for field in METRICS:
        y=np.stack([np.ravel(r["grades"][field]) for r in records])
        for rule,idx in dict(Original=None,Vote=ids,**routes).items():
            array=y if idx is None else np.repeat(y[idx,np.arange(1600)][None,:],4,axis=0)
            x=array.reshape(4,200,2,4).transpose(1,0,2,3).astype(float)
            tag=rule+"_"+field
            out[tag]=x.mean((1,2,3));out[tag+"_all"]=x.min((1,2,3))
            out[tag+"_X"]=x[:,:,:,[1,2]].mean((1,2,3));out[tag+"_M"]=x[:,:,:,[0,3]].mean((1,2,3))
    return out,dict(support)
def evaluate(kind,units,info,pins,prompts,routes):
    arms=ALLOWED[kind];stuff={};traces={}
    for j,m in enumerate(info["students"]):
        traces[m]={};level={}
        for name in arms:
            record=info["checks"][m]["arms"][name]
            study,arm=(record["archive"],record["arm"]) if kind==1106 else (1138,"Named"+name)
            panels=validated(study,m,arm,pins,record,prompts)
            if kind==1106:
                row=plain(panels);extra={}
                check={"pixel":"pixel","pixel_X":"pixel_X","pixel_all":"pixel_all","pixel_in_all":"pixel_allM"}
            else:
                row,extra=language(panels,routes)
                check={"Original_pixel":"pixel","Original_pixel_all":"all32","Original_valid":"valid"}
            for key,label in check.items():
                assert np.isclose(row[key].mean()*100,info["report"][name]["levels"][label]["by_fit"][j])
            level[name]=row
            traces[m][name]=dict(gpu=record["gpu"],cpu=record["cpu"],vote=extra)
        for x,y in ((1,0),(2,0),(2,1)):
            a,b=arms[x],arms[y]
            level[a+"-"+b]={k:v-level[b][k] for k,v in level[a].items()}
        if kind==1106:
            for name in arms:
                for op,fields in [("in",METRICS),("out",("exact",))]:
                    for ref in (name,"Coin") if name!="Coin" else (name,):
                        level[name+"_"+op+"-"+ref]={k+s:level[name][k+"_"+op+s]-level[ref][k+s] for k in fields for s in ("","_X","_M","_all")}
        else:
            for name in arms:
                for rule in ("Position","Name","Vote"):
                    level[name+"_"+rule+"-Original"]={k[9:]:level[name][rule+k[8:]]-v for k,v in level[name].items() if k.startswith("Original_")}
        for label,row in level.items():stuff.setdefault(label,[]).append(row)
        print(kind,m,"checked",flush=True)
    report={k:p.batch(units,np.ones(200,bool),p.combine(vals),seed=11452026) for k,vals in stuff.items()}
    return dict(report=report,checks=traces,students=info["students"])
def test():
    for seq,idx,status in [("xxyy",0,"tie"),("xyyy",1,"unique"),(["","a","","z"],1,"tie"),([""]*4,0,"fail")]:
        assert vote(seq)==(idx,status)
    task,_=d.checked()
    raw,new,routes=links(task)
    print("links",raw,Counter(routes["Name"]),flush=True)
def main():
    pins=c.pins([HERE,DOC,d.SCRIPT,d.OUT,Path(st.__file__),Path(p.__file__),origin.HERE,Path(base.__file__),*OLD.values()])
    task,_=d.checked()
    keys=[x["key"] for x in task["Dual"]]
    assert len(keys)==len(set(keys))==200
    a,b,routes=links(task)
    tests={1106:a,1138:b}
    data={str(k):evaluate(k,keys,read(src),pins,tests[k],routes) for k,src in OLD.items()}
    st.export(c.P/"1145"/"policies.json",dict(job=os.environ["SLURM_JOB_ID"],pins=pins,results=data,
              tests={str(k):v for k,v in tests.items()},routes=hx(routes)))
if __name__=="__main__":
    test()
    if sys.argv[1]=="main":main()
    else:assert sys.argv[1]=="test"
