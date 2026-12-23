"""Parse official TicketTalk training invocations into previous event, intervening utterances and current target."""
import os,sys,re,sqlite3,json,hashlib,unicodedata
from pathlib import Path
from collections import Counter,defaultdict
import fetch1013 as f
import cxstats as st
from cx937 import read,hx
from fetch1013 import ROOT,BASE,SHARDS,DOC
OUT=st.RESULTS/"1013";CENSUS=OUT/"census.json"
TAGS=re.compile(r"<(PN|PAN|PAV|PR|PRAN|PRAV|U|A|S)>")
ANSWER=re.compile(r"\[(PN|PAN|PAV)\]")
def name(s):return hashlib.sha256(("1013/"+s).encode()).hexdigest()
def selected(key):return int(key[:8],16)%10<7
def pins():
    f.files()
    return {str(p.relative_to(ROOT)):st.sha(p) for p in (Path(__file__),Path(f.__file__),DOC,BASE/"pinned.json",
                ROOT/"src/cx937.py",Path(st.__file__))}
def norm(x):return "".join(t for t in unicodedata.normalize("NFKD",x).casefold() if t.isalnum())
def ontology():return read(BASE/"ontology/apis.json")
def declared(api):return {m:set(v["args"].get("all_of",[])+v["args"].get("any_of",[])) for m,v in api.items()}
def call(tokens,allow):
    if len(tokens)<3 or len(tokens)%2!=1 or tokens[0][0]!="PN":return None,"call_shape"
    m=tokens[0][1]
    if m not in allow:return None,"method"
    args={}
    for (p,k),(v,y) in zip(tokens[1::2],tokens[2::2]):
        if p!="PAN" or v!="PAV" or not y.strip():return None,"key_value"
        if k in args:return None,"duplicate"
        if k not in allow[m]:return None,"unknown_role"
        args[k]=y
    return (m,args),"ok"
def response(tokens,m,api):
    if not tokens or tokens[0]!=("PR",m):return None,"response"
    out={};k=None
    for p,t in tokens[1:]:
        if p=="PRAN":
            if t in out or not t:return None,"response_field"
            if t not in api[m]["response"]["keys"]:return None,"response_role"
            k=t;out[t]=[]
        elif p=="PRAV" and k:out[k].append(t)
        else:return None,"response_shape"
    return (out,"ok") if out and all(len(v) for v in out.values()) else (None,"response_empty")

def parts(x):
    # TicketTalk Table 4. The latest event precedes <C>, and all older events follow.
    if x.count("<C>")==1:
        now,before=x.split("<C>")
    elif "<C>" not in x:now=x;before=""
    else:return None
    if not now.startswith(("<U>","<PR>")):return None
    return before+now

def parse(x,y,group,api,allow):
    raw=parts(x)
    if raw is None:return None,"context"
    dest,reason=call(list(zip(*([iter(ANSWER.split(y)[1:])]*2))),allow)
    if not dest:return None,"to_"+reason
    target,args=dest
    if "<PN>" not in raw:return None,"no_previous"
    pre,chunk=raw.rsplit("<PN>",1)
    full="<PN>"+chunk
    prior,sep,post=full.partition("<PR>")
    if not sep:return None,"previous_missing_reply"
    seq=TAGS.split(prior)[1:]
    prev,reason=call(list(zip(seq[0::2],seq[1::2])),allow)
    if not prev:return None,"from_"+reason
    fields=TAGS.split(sep+post)[1:];toks=list(zip(fields[0::2],fields[1::2]))
    j=next((i for i,(tag,text) in enumerate(toks) if tag in {"U","A","S"}),len(toks))
    msg=toks[j:]
    if any(tag not in {"U","A"} or not text.strip() for tag,text in msg):return None,"utterance"
    method,base=prev
    ret,reason=response(toks[:j],method,api)
    if ret is None:return None,reason
    ctx=norm(" ".join(t for tag,t in msg))
    utt=norm(" ".join(t for tag,t in msg if tag=="U"))
    rv=norm(" ".join(u for vs in ret.values() for u in vs))
    same=sorted(k for k,v in args.items() if k in base and v==base[k])
    old=sorted(k for k in same if norm(args[k]) and norm(args[k]) not in ctx and norm(args[k]) not in rv)
    changed=sorted(k for k in set(args)&set(base) if norm(args[k])!=norm(base[k]))
    literal=sorted(k for k in changed if norm(args[k]) and norm(args[k]) in utt and norm(base[k]) not in utt)
    new=sorted(set(args)-set(base))
    added=sorted(k for k in new if norm(args[k]) and norm(args[k]) in utt)
    returned=sorted(k for k in args if k in ret and args[k] in ret[k] and k not in same)
    return dict(key=hx([group,x,y]),dialogue=group,prior_key=hx([group,pre,prior]),query=hx([group,raw]),
         text=hx(raw),answer=hx([target,args]),prior=method,before=base,result=ret,after=msg,
         action=target,args=args,hidden=old,same=same,changed=changed,literal=literal,new=new,
         added=added,returned=returned,current_event="user" if msg else "response"),"ok"

def scan():
    api=ontology();allow=declared(api);counts=Counter();table=Counter();group=set()
    valid=[];all_rows=set();seen=set();prompt=defaultdict(set)
    for k in SHARDS:
        with (BASE/k).open() as fh:
            for line in fh:
                parts0=line.rstrip("\r\n").split("\t")
                if len(parts0)!=3:
                    counts["bad_columns"]+=1;continue
                x,y,uid=parts0
                key=name(uid)
                if not selected(key):continue
                counts["selected"]+=1;group.add(key)
                if not y.startswith("[PN]"):continue
                counts["invocations"]+=1
                raw=parts(x)
                if raw is not None:all_rows.add(hx([key,raw,ANSWER.sub(r"<\1>",y)]))
                r,why=parse(x,y,key,api,allow)
                table[why]+=1
                if r:
                    if r["key"] in seen:
                        counts["duplicates"]+=1;continue
                    seen.add(r["key"]);valid.append(r)
                    prompt[r["text"]].add(r["answer"])
    counts["dialogues"]=len(group)
    assert counts["invocations"]==sum(table.values())
    for x in valid:
        x["verified_prior"]=int(x["prior_key"] in all_rows)
        x["unique"]=int(len(prompt[x["text"]])==1)
    return valid,dict(counts),dict(table)
def stats(rows):
    transitions=Counter();subjects=defaultdict(set);totals=Counter();pairs=defaultdict(Counter)
    for x in rows:
        t=x["prior"]+"-"+x["action"]
        flags=dict(any=True,same_method=x["prior"]==x["action"],check=x["verified_prior"],unambiguous=x["unique"],
                 hidden=x["hidden"],carry=x["same"],change=x["changed"],literal=x["literal"],user=x["after"],
                 added=x["new"],explicit=x["added"],answer_from_result=x["returned"],
                 hidden_change=x["hidden"] and x["changed"],hidden_literal=x["hidden"] and x["literal"],
                 hidden_new=x["hidden"] and x["added"],hidden_response=x["hidden"] and x["returned"])
        for k,v in flags.items():
            if v:
                totals[k]+=1;subjects[k].add(x["dialogue"]);pairs[t][k]+=1
        transitions[t]+=1
    return dict(calls=dict(totals),dialogues={k:len(u) for k,u in subjects.items()},pairs={k:dict(v) for k,v in pairs.items()})
def records():
    rows,counts,filters=scan()
    retained=[x for x in rows if x["unique"] and x["verified_prior"]]
    sample=dict(rows=len(rows),flow=counts,filters=filters,raw=stats(rows),supported=stats(retained),key=hx(retained))
    return retained,sample
def checked():
    z=read(CENSUS)
    assert z["pins"]==pins()
    rows,meta=records();assert meta==z["census"]
    return rows
def main():
    src=pins();rows,s=records()
    print(s["flow"],s["filters"],flush=True)
    for k in ("raw","supported"):print(k,s[k]["calls"],s[k]["dialogues"],flush=True)
    st.export(CENSUS,dict(job=os.environ["SLURM_JOB_ID"],pins=src,census=s))
if __name__=="__main__":main()
