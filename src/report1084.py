"""Score a client's identical action under two installations and pair every accepted suffix."""
from pathlib import Path
import os,sys,itertools,sqlite3
import numpy as np
import clients1084 as task
import check1084 as check
import report1072 as b
from report1072 import c,w,d,e,hx,st,p,read
from clients1084 import g
HERE=Path(__file__).resolve()
def audit(m,s,obs,src):
    fixed={};bills={}
    stock=b.load(1078,m,"107801","Stem",src,task.stem)
    practice=d.sequence(d.checked()["groups"],"practice")
    q=stock["panels"]["practice"]["Direct"]["grades"]["approved"]
    expected=sum(v for t,v in zip(practice,q) if t[0]["op"]==task.OP)
    for a,z in obs.items():
        mode,world=g.fit(a)
        meta=z["details"];cost=z["cost"]
        assert meta["n"]==expected==cost["mass"]
        assert cost["n"]==32*expected and cost["steps"]==(expected+3)//4
        assert cost["nonzero"]==expected*(16 if mode=="Full" else 8)
        assert meta["installed"]==world and meta["names"]==list(g.names(s))
        for j in ("n","physical","approved","ranks","prompts","active","names","answers","evaluation"):
            assert meta[j]==fixed.setdefault(j,meta[j])
        for j,v in cost.items():
            if j!="nonzero":assert v==fixed.setdefault("bill_"+j,v)
        for j in ("padded","rendered"):assert z[j]==fixed.setdefault(j,z[j])
        proof=read(c.dest(1084,m,s,a)/"checked.json")
        assert proof["registration"]==c.pins([check.HERE,check.DOC])
        src.update(proof["registration"])
        f=c.folder(1084,m,s,a,proof["gpu"])
        seal=read(f/"sealed.json");assert seal["details"]==meta
        raw=read(f/"generations.json");assert raw["0"]==raw["1"] and len(raw["0"])==3200
        signs={(i,j):r for i,j,r,count in meta["support"]}
        possible=g.solutions(signs)
        assert possible==meta["solutions"] and len(possible)==(4 if mode=="Separate" else 2)
        assert meta["decoder"]==[[possible[0][i]^possible[0][4+j] for j in g.N] for i in g.N]
        for i,j,t,n in meta["support"]:
            assert n==sum(int((i,j) in g.edges(mode,world,r,expected)) for r in range(expected))
            assert t==g.flip(world,i,j)
        if mode=="Separate":assert set(signs)==g.D
        elif mode=="Link":assert set(signs)==g.bridge(world)
        else:assert set(signs)==g.ALL
        bills[a]=dict(**{j:z[j] for j in ("padded","seconds","peak","calls","train","cost","details","rendered")},
                gpu=proof["gpu"],ids=hx(raw["0"]))
    return bills
def values(z,world,rule):
    p=z["panels"][str(world)][rule]
    obs={k:np.asarray(v,float).reshape(100,2,16) for k,v in p["grades"].items()}
    assert np.array_equal(obs["success"],obs["approved"])
    assert np.array_equal(obs["success"]+obs["wrong"],obs["valid"])
    obs["tokens"]=np.array(p["budget"],float).reshape(100,2,16)/100
    other=z["panels"][str(1-world)][rule]["grades"]
    opposite=np.asarray(other["success"],float).reshape(100,2,16)
    # Only queried across components, where the other installation gives exactly the reversed color.
    obs["wrong_other"]=np.zeros_like(opposite)
    across=np.array([pair not in g.D for pair in g.EDGES])
    assert np.all(opposite[:,:,across]+obs["success"][:,:,across]<=1)
    assert np.array_equal(opposite[:,:,~across],obs["success"][:,:,~across])
    obs["wrong_other"][:,:,across]=opposite[:,:,across]
    obs["other_world"]=opposite
    obs["correct_advantage"]=obs["success"]-opposite
    return obs
def select(y,pairs,fields):
    take=np.array([t in pairs for t in g.EDGES]);assert take.any()
    out={k:y[k][:,:,take].mean((1,2)) for k in fields}
    for k in ("success","valid","edit","object"):
        out[k+"_all"]=y[k][:,:,take].min((1,2))
    return out
def summarize(obs,kind,rule):
    fields=("success","valid","wrong","copy","edit","object","tokens","other_world","correct_advantage")
    points=[];byedge={}
    for world in (0,1):
        arm="Separate" if kind=="Separate" else kind+str(world)
        y=values(obs[arm],world,rule)
        groups={"probe":g.COMMON,"all":g.ALL,"local":g.D,"cross":g.ALL-g.D,
            "link":g.bridge(world),"linkoutside":g.ALL-g.bridge(world),"exchanged":g.bridge(world)-g.D}
        p={}
        for label,pairs in groups.items():
            names=fields+(("wrong_other",) if label in ("probe","cross","exchanged") else ())
            p.update({label+"_"+k:v for k,v in select(y,pairs,names).items()})
        if rule=="Symbolic" and kind!="Separate":assert p["all_success_all"].min()==1.
        if kind!="Separate" and rule=="AgentEdit":
            assert (p["all_success"]==p["all_edit"]).all()
        points.append(p)
        byedge[str(world)]={k:st.rounded(100*v.mean((0,1)).reshape(4,4)) for k,v in y.items()
                   if k in ("success","valid","wrong","edit","object","copy")}
    q={k:(points[0][k]+points[1][k])/2 for k in points[0]}
    q["probe_joint"]=points[0]["probe_success_all"]*points[1]["probe_success_all"]
    for j,one in enumerate(points):
        for k in ("probe_success","probe_success_all","probe_wrong_other","local_success","all_success_all","link_success"):
            q["w"+str(j)+"_"+k]=one[k]
    if kind=="Separate":
        assert (q["probe_success"]<=.5).all() and (q["probe_success_all"]<=.5).all() and q["probe_joint"].max()==0
        assert np.all(q["probe_correct_advantage"]==0)
    return q,byedge
def analyze(obs,kinds):
    out={};detail={}
    for kind in kinds:
        for rule in ("Direct","Symbolic","AgentEdit"):
            name=kind if rule=="Direct" else kind+"_"+rule
            out[name],detail[name]=summarize(obs,kind,rule)
    contrasts=[(kind,"Separate") for kind in kinds if kind!="Separate"]
    contrasts.extend([(k,"Link") for k in kinds if k not in ("Separate","Link")])
    contrasts.append(("Full","Cover"))
    for x,y in contrasts:
        if x in out and y in out:out[x+"-"+y]={k:v-out[y][k] for k,v in out[x].items()}
    return out,detail
def main(tag,mm,ss,aa):
    models,seeds,kinds=[k.split(",") for k in (mm,ss,aa)]
    assert all(k and len(set(k))==len(k) for k in (models,seeds,kinds))
    arms=[a for k in kinds for a in (["Separate"] if k=="Separate" else [k+"0",k+"1"])]
    assert set(arms)<=set(g.ARMS)
    g.theorem()
    src={**b.pins(),**c.pins([HERE,task.HERE,g.DOC,g.HERE,task.stem.HERE,task.stem.DOC,task.old.HERE,task.old.DOC,
                task.base.HERE,task.base.DOC])}
    ids=[x["key"] for x in d.checked()["groups"]["test"] if x["op"]==task.OP]
    assert len(set(ids))==len(ids)==100
    fits=[];bills={};tables={};bins={}
    for m,s in itertools.product(models,seeds):
        obs={a:b.load(1084,m,s,a,src,task) for a in arms}
        label=m+"_"+s;fits.append([m,s]);bills[label]=audit(m,s,obs,src)
        group,tables[label]=analyze(obs,kinds)
        for name,v in group.items():bins.setdefault(name,[]).append(v)
        print(label,{k:round(group[k]["probe_success_all"].mean()*100,2) for k in kinds},flush=True)
    report={k:p.batch(ids,np.ones(100,bool),p.combine(v),seed=10842026) for k,v in bins.items()}
    st.export(st.RESULTS/"1084"/(tag+".json"),dict(pins=src,job=os.environ["SLURM_JOB_ID"],fits=fits,arms=arms,
                  bills=bills,report=report,tables=tables,probe=g.COMMON))
if __name__=="__main__":main(*sys.argv[1:])
