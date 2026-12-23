"""Run each candidate on the current read-only service at the previous display setting."""
from pathlib import Path
import os,sys,itertools,sqlite3,json
from collections import Counter
import numpy as np
import report1072 as b
import report1078 as intro
import repeat1080 as task
from report1072 import read,w,c,d,e,st,hx
HERE=Path(__file__).resolve()
DOC=task.ROOT/"notes/1082_pre.md"
POLICIES=("Direct","Check","Change","Carry","Edit","CarryEdit","EditOnly")
def request(op,text):
    vals=[]
    for template in d.EDITS[op]:
        a,z=template.split("{}")
        if text.startswith(a) and text.endswith(z):
            v=text[len(a):-len(z)]
            assert template.format(v)==text
            vals.append(int(v) if op=="Swatch" else v)
    assert len(vals)==1
    return vals[0]
def prepare(t,proposal,fixture):
    op=t[0]["op"];h=e.FIELD[op]
    raw=d.prompt(*t)
    text=raw.split("\nEarlier call: ")[1]
    literal,end=text.split("\n\nUser: ")
    prefix,call=literal.split(" ",1)
    prior=json.loads(call)
    assert prefix==op and e.valid(op,prior)
    stored=fixture["records"][d.logged(*t)]
    assert stored["parameters"]==prior and stored["nonempty"]
    asked=request(op,end.split("\n\nCurrent tool documentation: ")[0])
    assert asked==t[0]["edits"][t[2]] and asked!=prior[h]
    restored,carried=None,None
    if proposal is not None:
        assert e.valid(op,proposal)
        restored=dict(proposal);restored[h]=prior[h]
        carried=dict(prior);carried[h]=proposal[h]
        assert e.valid(op,restored) and e.valid(op,carried)
    return op,prior,stored["sha"],proposal,restored,carried,asked
def choose(mode,op,original,receipt,a,back,carry,wanted,probe):
    # The probe closes over a particular deployment, revealing only a digest.
    if a is None or mode=="Direct":return a,0
    key=e.FIELD[op]
    if mode in ("Change","Carry") and a[key]==original[key]:return None,0
    if mode in ("Edit","CarryEdit","EditOnly"):
        if a[key]!=wanted:return None,0
        if mode=="EditOnly":return a,0
    if probe(back)==receipt:return a,1
    if mode not in ("Carry","CarryEdit") or original==back:return None,1
    return (carry if probe(original)==receipt else None),2
def origin(m,s,arm,src):
    if arm=="Stem":
        z,f=intro.origin(m,src);study=1078
    else:
        study=1080
        z=b.load(study,m,s,arm,src,task)
        proof=read(c.dest(study,m,s,arm)/"checked.json")
        f=c.folder(study,m,s,arm,proof["gpu"])
        assert z["details"]==read(f/"sealed.json")["details"]
    proof=read(c.dest(study,m,s,arm)/"checked.json")
    return z,read(f/("executed_"+proof["cpu"]+".json"))
def records(xs,tab,service,fixture):
    out=[]
    for t,key in zip(xs,tab["transactions"],strict=True):
        a=service[key]["parameters"] if key else None
        assert e.key(*w.action(t,a))==key
        out.append(prepare(t,a,fixture))
    return out
def audit(xs,tab,rows,fixture,live):
    solutions={k:[] for k in POLICIES};costs={k:[] for k in POLICIES}
    for t,row in zip(xs,rows,strict=True):
        def probe(a):return live[e.key(*w.action(t,a))]["sha"]
        for k in POLICIES:
            # No access to the desired edit in the three main gates.
            y,n=choose(k,*row[:-1],row[-1] if k in ("Edit","CarryEdit","EditOnly") else None,probe)
            solutions[k].append(y);costs[k].append(n)
    tables={k:w.score(xs,line,tab["budget"],fixture,live) for k,line in solutions.items()}
    assert tables["Direct"]=={k:v for k,v in tab.items() if k!="outputs"}
    return tables,costs
def features(xs,tables,costs):
    out={};allvals={}
    direct=tables["Direct"]["grades"]
    old=np.array(direct["success"],float)
    wrong=np.array(direct["wrong"],float)
    for k,tab in tables.items():
        g=tab["grades"];success=np.array(g["success"],float);mistakes=np.array(g["wrong"],float)
        v=b.features(xs,tab)
        pick=("success","success_all","success_X","success_M","valid","invalid","wrong","wrong_X","wrong_M","U1","U2","edit","equivalent","approved","tokens")
        q=out[k]={a:v[a] for a in pick}
        q.update(lost=(old*(1-success)).reshape(-1,8).mean(1),gained=((1-old)*success).reshape(-1,8).mean(1),
              survive=(wrong*mistakes).reshape(-1,8).mean(1),bad=wrong.reshape(-1,8).mean(1),
              calls=np.array(costs[k],float).reshape(-1,8).mean(1))
        assert np.allclose(q["success"]+q["wrong"]+q["invalid"],1)
        assert np.allclose(q["gained"]-q["lost"],q["success"]-out["Direct"]["success"])
        if k!="Direct":out[k+"-Direct"]={j:x-out["Direct"][j] for j,x in q.items()}
    for k,y in (("Carry","Change"),("CarryEdit","Edit"),("Edit","Check")):
        out[k+"-"+y]={f:v-out[y][f] for f,v in out[k].items()}
    return out
def coverage(groups,tables,costs):
    audit={}
    for name in ("Window","Swatch","all"):
        keep=np.array([t[0]["op"]==name or name=="all" for t in groups])
        def flags(k,a):return np.array(tables[k]["grades"][a],int)[keep]
        exact=flags("Direct","approved")
        out=audit[name]={}
        for k,tab in tables.items():
            v=flags(k,"valid");g=flags(k,"success")
            out[k]=dict(n=int(len(v)),keep=int(v.sum()),correct=int(g.sum()),false=int((v-g).sum()),
             removed=int((exact*(1-v)).sum()),added=int(((1-exact)*v).sum()),lost=int((exact*(1-g)).sum()),
             calls=int(np.array(costs[k],int)[keep].sum()),equal_bits=bool(np.array_equal(exact,v)),
             admission=hx(v.tolist()),correct_bits=hx(exact.tolist()))
    return audit
def main(tag,mm,aa="Stem",seed="107301"):
    arms=aa.split(",");models=mm.split(",")
    assert all(a and len(a)==len(set(a)) for a in (arms,models))
    src={**b.pins(),**c.pins([HERE,DOC,intro.HERE,intro.task.HERE,intro.task.DOC,task.HERE,task.DOC,task.old.HERE,task.old.DOC])}
    fixture=d.checked();seq=w.sequences(fixture);cases={};requests={};probes=set()
    for m in models:
        for a in arms:
            s="107801" if a=="Stem" else seed
            z,service=origin(m,s,a,src)
            for name,panel in z["panels"].items():
                tab=panel["Direct"];items=records(seq[name],tab,service,fixture)
                cases[m,s,a,name]=(items,tab)
                for t,entry in zip(seq[name],items,strict=True):
                    op,prior,digest,act,restore,carry,edited=entry
                    if act is None:continue
                    for query in (act,restore,prior,carry):
                        args=w.action(t,query);key=e.key(*args)
                        assert requests.setdefault(key,args)==args
                        if query in (restore,prior):probes.add(key)
    print("queries",len(requests),"restored",len(probes),flush=True)
    live=w.invoke(fixture,requests.values())
    assert set(live)==set(requests)
    job=os.environ["SLURM_JOB_ID"]
    dest=st.RESULTS/"1082"/("requests_"+job+".json")
    dest.parent.mkdir(parents=True,exist_ok=True)
    assert not dest.exists()
    task.put(dest,live);assert read(dest)==live
    src.update(c.pins([dest]))
    bills={};practice={};bins={};fits={}
    for (m,s,a,name),(items,tab) in cases.items():
        tables,costs=audit(seq[name],tab,items,fixture,live)
        bill=bills.setdefault(m+"_"+s+"_"+a,{})
        bill[name]={k:dict(accepted=hx(val["transactions"]),calls=sum(costs[k]),n=len(items),
                wrong=sum(val["grades"]["wrong"]),success=sum(val["grades"]["success"])) for k,val in tables.items()}
        if name=="practice":
            practice[m]=coverage(seq[name],tables,costs)
            print(m,practice[m]["all"]["Change"]["keep"],practice[m]["all"]["Change"]["false"],flush=True)
            continue
        if name=="test":fits.setdefault(a,[]).append([m,s])
        result=features(fixture["groups"]["test"],tables,costs)
        for k,v in result.items():bins.setdefault(a,{}).setdefault(name,{}).setdefault(k,[]).append(v)
    assert all([m for m,s in f]==models for f in fits.values())
    report={a:{name:b.bootstrap(fixture["groups"]["test"],tab) for name,tab in group.items()} for a,group in bins.items()}
    st.export(st.RESULTS/"1082"/(tag+".json"),dict(job=job,pins=src,fits=fits,report=report,practice=practice,bills=bills,
             n_probes=len(probes),n_executed=len(live),known=sum(k in fixture["records"] for k in live)))
if __name__=="__main__":main(*sys.argv[1:])
