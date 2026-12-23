"""Recover donor pairs without archive IDs, registry or version labels from admitted log strings."""
import sqlite3,sys,os,re,itertools,json
from collections import defaultdict,Counter
from pathlib import Path
import exchange1030 as ex
from exchange1030 import c,v,l,r,p,q,ROOT,hx,read,parse,registry,sha
import cxstats as st
DOC=ROOT/"notes/1068_pre.md"
HERE=Path(__file__).resolve()
def tagmenu(menu):
    title,*lines=menu.split("\n")
    assert title=="Available methods (? marks optional fields):"
    result={}
    for line in lines:
        head,sep,desc=line.partition(") — ")
        assert sep
        op,sep,fields=head.partition("(")
        assert sep and op and op not in result
        args=fields.split(", ") if fields else []
        required={arg for arg in args if not arg.endswith("?")}
        possible={arg.rstrip("?") for arg in args}
        assert len(possible)==len(args)
        result[op]=(required,possible)
    return result
def tagdemo(text):
    utter,sep,raw=text.rpartition("\nCall: ")
    assert sep and utter and raw
    name,args=parse(dict(text=raw,stopped=True,special=False))
    assert name and args is not None and all(type(v)==str for v in args.values())
    return utter,name,set(args)
def observed(log):
    assert isinstance(log,list)
    cache={};stats=[]
    for menu,demo1,demo2 in log:
        assert all(type(u)==str for u in (menu,demo1,demo2))
        if menu not in cache:cache[menu]=tagmenu(menu)
        ops=cache[menu]
        demos=[tagdemo(t) for t in (demo1,demo2)]
        accepted=all(n in ops and ops[n][0]<=args<=ops[n][1] for utter,n,args in demos)
        stats.append((tuple(utter for utter,n,args in demos),menu,accepted))
    return stats
def choose(log,priority):
    slots=observed(log)
    assert len(priority)==len(slots)==len(set(priority))
    buckets=defaultdict(lambda:defaultdict(list))
    for j,(texts,menu,legal) in enumerate(slots):
        if legal:buckets[texts][menu].append(j)
    donor=list(range(len(log)));pairs=[]
    for texts,menus in sorted(buckets.items()):
        if len(menus)!=2:continue
        a,b=[sorted(menus[t],key=lambda i:priority[i]) for t in sorted(menus)]
        for i,j in zip(a,b):
            assert donor[i]==i and donor[j]==j and i!=j
            donor[i]=j;donor[j]=i;pairs.append(sorted((i,j)))
    return donor,dict(compatible=sum(z[-1] for z in slots),groups=len(buckets),possible=sum(len(q)==2 for q in buckets.values()),
        ambiguous=sum(len(q)>2 for q in buckets.values()),moved=2*len(pairs),pairing=hx(sorted(pairs)))
def observations(text):
    return [(row["menu"],*row["examples"]) for row in text]
def from_visible(text,s):
    return [hx(["1068row",str(s),row["request"],j]) for j,row in enumerate(text)]
def order(keys,donor,s):
    def priority(i):return hx(["1030order",s,keys[i]])
    units=[sorted([i,j],key=priority) for i,j in enumerate(donor) if i<j]
    singles=sorted((i for i,j in enumerate(donor) if i==j),key=priority)
    units+=[singles[k:k+2] for k in range(0,len(singles),2)]
    units.sort(key=lambda a:(len(a)==1,hx(["1030batch",s,[keys[i] for i in a]])))
    schedule=[j for group in units for j in group]
    assert sorted(schedule)==list(range(len(keys)))
    return [schedule[j:j+4] for j in range(0,len(schedule),4)]
def prompts(text,donor):
    return [ex.render(row,text[donor[i]]["examples"]) for i,row in enumerate(text)]
def brief(observed_log,raw,donor):
    n=len(raw)
    assert sorted(donor)==list(range(n))
    slots=observed(observed_log)
    miss=sum(t[2]!=(x["menu"]==x["lang"]) for t,x in zip(slots,raw))
    old=defaultdict(set)
    for v,x in zip(slots,raw):old[v[0]].add(x["docs"])
    wrong=sum(raw[j]["docs"]!=raw[i]["docs"] for i,j in enumerate(donor))
    flipped=sum(x["menu"]!=raw[j]["lang"] for x,j in zip(raw,donor))
    return dict(compatibility_errors=miss,mixed_groups=sum(len(t)>1 for t in old.values()),
          mixed_items=sum(len(old[t[0]])>1 for t in slots),wrong_identity=wrong,conflicts=flipped)
def steps(tk,text,batches,donor,ids):
    raw=prompts(text,donor)
    tokens=l.inputs(tk,raw)
    assert all(len(x)+len(t["emitted"])<=4096 for x,t in zip(tokens,text))
    out=[]
    for g in batches:
        old=Counter(y for j in g for y in text[j]["observed"])
        new=Counter(y for j in g for y in tokens[j])
        assert old==new and set(g)=={donor[j] for j in g}
        out.append([(ids[i],tokens[i],text[i]["emitted"],1.) for i in g])
    return out
def check(m,s):
    b,w,book,folder,sig=ex.context(m,s,"One_Block")
    src={**sig["files"],**c.pins([HERE,DOC,Path(ex.__file__),ex.DOC,Path(st.__file__)])}
    tk=q.r.CachedSize(c.get_tokenizer(m))
    evidence=ex.logs(tk,b,book,folder,m,s)("One")
    rows,text,info=evidence
    keys=[t["key"] for t in rows]
    priority=[hx(["1029pair",str(s),k,0]) for k in keys]
    log=observations(text)
    assert len(log)==len(text)==info["total"]
    donor,stat=choose(log,priority)
    alter,other=choose(log,from_visible(text,s))
    # All archive and version info enters here only for comparison with hidden assignments.
    pairs,census=registry.pairs(rows,s,"Block")
    actual=[pairs.get((i,0),(i,0))[0] for i in range(len(rows))]
    assert sum(i!=v for i,v in enumerate(actual))==census["items"]
    batches=order(keys,donor,s)
    tables={}
    for arm,perm in (("One_Block",donor),("One_Replay",list(range(len(rows))))):
        base=st.check(1030,m,s,arm,src)
        current=base["details"]
        assert all(current["collect"][k]==info[k] for k in ("total","inputs_hash","outputs_hash"))
        train=steps(tk,text,batches,perm,keys)
        ref,plan=ex.trainset(tk,evidence,s,arm.split("_")[1])
        assert plan["step_hash"]==current["step_hash"]==hx(ref)
        equal=train==ref
        assert equal==(hx(train)==current["step_hash"])
        tables[arm]=dict(identical=equal,step_hash=hx(train),prior=current["step_hash"],bill=l.summarize(train))
    assert (donor==actual)==tables["One_Block"]["identical"] or not tables["One_Replay"]["identical"]
    def score(candidate):
        return dict(**brief(log,rows,candidate),exact=actual==candidate,
              diff=sum(a!=b for a,b in zip(candidate,actual)),
              unique_difference=sum((i==a)!=(i==b) for i,(a,b) in enumerate(zip(candidate,actual))),
              donors=hx(candidate))
    result=dict(job=os.environ["SLURM_JOB_ID"],pins=src,model=m,seed=s,n=len(rows),inputs=hx(log),
              hidden=census,controls=tables,primary=dict(**stat,**score(donor)),visible=dict(**other,**score(alter)))
    print(m,s,len(rows),stat,score(donor),score(alter),flush=True)
    st.export(st.RESULTS/"1068"/"audit"/(m+"_"+s+".json"),result)
if __name__=="__main__":check(*sys.argv[1:])
