"""Seal components including every exposed passage, without access to reference text."""
import json,sys,os
from collections import Counter
from rank2 import hotpot_stage as s
from rank2.hotpot_stage import sha,ROOT,BASE,Path,h,text,save

PLAN=ROOT/"prereg/rank2_hotpot_enrollment.md"
MANIFEST=ROOT/"rank2/evidence/hotpot_enroll.json"


def pins():
    paths=[s.MANIFEST,Path(__file__),Path(s.__file__),PLAN]
    return {str(p.resolve().relative_to(ROOT)):sha(p) for p in paths}


def finalize():
    stage,src=s.read()
    rows=s.masked()
    _,earlier=s.prior()
    before={text.identifier(x)for x in earlier if x.strip()}
    banks=[]
    good=[]
    for i,j in enumerate(src["indices"]):
        b=s.filter_row(rows[j])
        assert rows[j]["question"]==src["questions"][i]
        for k in ("e","r"):
            assert b[k]==src[k+"_index"][i] and s.render(b["docs"],b[k])==src[k][i]
        if any(text.identifier(b["docs"][k][1]) in before for k in b["e"]+b["r"]):
            continue
        good.append(i)
        banks.append(b)
    assert len(good)>7000
    data={k:[v[j] for j in good] for k,v in src.items()
          if k not in ("groups","select","cross","shared")}
    items=[rows[j] for j in data["indices"]]
    data["groups"]=s.links(items,banks,"er")
    data["select"]=s.split(data["groups"])
    data["types"]=[r["type"] for r in items]
    roster,seq=data["groups"],data["select"]
    visible={True:set(),False:set()}
    hidden={True:set(),False:set()}
    for side,b in zip(seq,banks):
        for j,(title,body) in enumerate(b["docs"]):
            target=visible if j in b["r"]+b["e"] else hidden
            target[side].update((k,text.identifier(val)) for k,val in enumerate([title,body]) if val.strip())
    assert not visible[True]&visible[False]
    all_text={t:hidden[t]|visible[t] for t in (True,False)}
    flags=[]
    for side,b in zip(seq,banks):
        flags.append(any((k,text.identifier(val)) in all_text[not side]
                         for j,row in enumerate(b["docs"]) if j not in b["r"]+b["e"]
                         for k,val in enumerate(row) if val.strip()))
    data["extra_distractor_links"]=flags
    report={}
    for name,side in [("all",None),("history",True),("assessment",False)]:
        ix=[i for i,a in enumerate(seq) if side is None or a==side]
        report[name]=dict(n=len(ix),**s.counters([roster[i] for i in ix]),
            type=dict(Counter(data["types"][i] for i in ix)),
            hits=dict(sorted(Counter(str(len(set(banks[i]["e"])&set(banks[i]["r"]))) for i in ix).items())),
            hidden_match=sum(flags[i] for i in ix))
    assert report["history"]["groups"]+report["assessment"]["groups"]==report["all"]["groups"]
    return data,dict(eligible=len(items),excluded=stage["screen"]["rows"]-len(items),panels=report)


def read(path=MANIFEST):
    s.check_raw()
    z=json.loads(path.read_bytes())
    assert __debug__ and z["pins"]==pins() and z["salt"]==s.SALT
    f=BASE/z["job"]/"panel.json"
    assert not f.is_symlink() and sha(f)==z["sha"]
    data=json.loads(f.read_bytes())
    assert all(len(v)==z["eligible"] for v in data.values())
    assert data["indices"]==sorted(set(data["indices"])) and data["select"]==s.split(data["groups"])
    assert all(isinstance(x,bool) for x in data["select"]) and all(data["questions"])
    return z,data


def main(*args):
    d=s.prev.private()
    p=pins()
    data,stats=finalize()
    save(d/"panel.json",data)
    out=dict(job=os.environ["SLURM_JOB_ID"],pins=p,salt=s.SALT,**stats,sha=sha(d/"panel.json"))
    if args:
        assert args==("verify",)
        earlier,src=read()
        assert data==src and earlier==dict(out,job=earlier["job"])
    save(d/MANIFEST.name,out)
    assert read(d/MANIFEST.name)==(out,data)
    print("PASS",stats,flush=True)


if __name__=="__main__":
    main(*sys.argv[1:])
