"""Measure literal edits where unaltered TicketTalk user turns conflict with earlier calls."""
import os,sys,sqlite3,re,itertools
from pathlib import Path
from collections import Counter,defaultdict
import tickets1013 as t
from tickets1013 import ROOT,st,hx,norm,read
DOC=ROOT/"notes/1015_pre.md"
CENSUS=st.RESULTS/"1015"/"census.json"
SKIP={"none","notsure","unknown","na","any","true","false","yes","no","null","dontcare","other","all"}
def usable(x):return bool(norm(x)) and norm(x) not in SKIP
def category(x):
    if not usable(x):return "skip"
    if re.fullmatch("[0-9]+",x):return "int"
    if re.fullmatch(r"[0-9]{1,2}(?::[0-9]{2})?\s*(?:[ap]\.?m\.?)?",x.lower()):return "time"
    return "name"
def explicit(x,user):
    if not usable(x):return False
    z=list(re.finditer(r"(?<!\w)"+re.escape(x)+r"(?!\w)",user,re.I))
    return len(z)==1 and not re.search(r"(?:\bnot\b|\bno\b|n't\b|\bavoid\b|\bexcept\b|\binstead of\b|\bother than\b|\bmore than\b|\bless than\b)\s*$",user[:z[0].start()],re.I)

def label(x,roles,api):
    if not x["after"] or x["after"][-1][0]!="U":return None
    old=x["before"];new=x["args"];user="\n".join(b for a,b in x["after"] if a=="U")
    ctx=norm(" ".join(z for _,z in x["after"]));response=norm(" ".join(u for vs in x["result"].values() for u in vs))
    occ=Counter(norm(q) for y in (old,new) for q in y.values())
    hide=sorted(k for k in x["hidden"] if k!="attribute" and usable(new[k]) and occ[norm(new[k])]==2)
    exp=sorted(k for k,z in new.items() if k!="attribute" and explicit(z,user) and k not in hide)
    legal=sorted(k for k in exp if k in roles[x["prior"]])
    replace=[k for k in exp if k in x["changed"] and usable(old[k]) and norm(old[k]) not in ctx]
    repeats=[k for k in exp if k in x["same"]];add=[k for k in exp if k in x["new"]]
    checks=[k for k in legal if k in repeats+replace+add and
            occ[norm(new[k])]==(2 if k in repeats else 1) and norm(new[k]) not in response]
    strict=all(set(api[m]["args"].get("all_of",[]))<=set(arg) for m,arg in ((x["prior"],old),(x["action"],new)))
    reply=[k for k in x["returned"] if norm(new[k]) not in ctx]
    valid=bool(strict and not reply)
    return dict(silent=hide,spoken=exp,legal=legal,overwrite=replace,repeat=repeats,add=add,checks=checks,
           valid=int(valid),strict=int(strict),reply=reply,mention=int(any(norm(v) in ctx for v in old.values())))
def pins():
    return {**t.pins(),**{str(p.relative_to(ROOT)):st.sha(p) for p in [DOC,Path(__file__),t.CENSUS]}}
def process():
    src=t.checked();api=t.ontology();allowed=t.declared(api)
    rows=[];counts=Counter();dialogs=defaultdict(set);methods=defaultdict(Counter);roles=defaultdict(Counter);groups=defaultdict(Counter)
    for x in src:
        z=label(x,allowed,api)
        if z is None:continue
        p=x["prior"];a=x["action"];change=bool(x["changed"]);h=bool(z["silent"]);ok=z["valid"]
        groups0=dict(all=True,silent=h,strict=z["strict"],valid=ok,new=z["add"],explicit=z["spoken"],changed=change,
              both=h and change,main=h and ok,swap=h and ok and bool(z["overwrite"]),hidden_added=h and ok and bool(z["add"]),
              control=h and ok and not change,repeat=h and ok and bool(z["repeat"]),
              train=h and ok and bool(z["checks"]),train_no_change=h and ok and bool(z["checks"]) and not change,
              train_added=h and ok and bool(set(z["add"])&set(z["checks"])),attr="attribute" in x["changed"],
              weak=ok and h and change and not z["overwrite"],swap_train=h and ok and bool(set(z["checks"])&set(z["overwrite"])))
        for k,b in groups0.items():
            if not b:continue
            counts[k]+=1;dialogs[k].add(x["dialogue"]);methods[k][p+"-"+a]+=1
            r=z["overwrite"] if k.startswith("swap") else z["checks"]
            roles[k].update(r);groups[k].update(category(x["args"][i]) for i in r)
        rows.append(dict(x,study=z,groups=[k for k,b in groups0.items() if b]))
    return rows,dict(ids=hx([x["key"] for x in rows]),counts=dict(counts),dialogues={k:len(v) for k,v in dialogs.items()},
                    methods={k:dict(v) for k,v in methods.items()},roles={k:dict(v) for k,v in roles.items()},
                    types={k:dict(v) for k,v in groups.items()})
def checked():
    d=read(CENSUS)
    assert pins()==d["pins"]
    rows,z=process();assert z==d["report"]
    return rows
def main():
    src=pins();xs,z=process()
    print(z["counts"],z["dialogues"],flush=True)
    for k in ("swap","train","train_no_change"):print(k,z["roles"].get(k),z["methods"].get(k),flush=True)
    st.export(CENSUS,dict(job=os.environ["SLURM_JOB_ID"],pins=src,report=z))
if __name__=="__main__":main()
