"""970. Physical copies of eligible public train databases using synthetic column codes.
The only writes construct the temporary store from trusted schema inventory and bound values.
Every query, including the reference, runs through the bounded read-only evaluator.
"""
from pathlib import Path
import os,sys,sqlite3,re,zipfile,tempfile,json,math,hashlib
from collections import defaultdict,Counter
from contextlib import contextmanager,ExitStack,closing
from functools import lru_cache
import cxstats as st
import schema_load as raw
import sql_guard as guard

ROOT=st.ROOT;OUT=st.RESULTS/"970";DOC=ROOT/"notes/970_design.md"
REV=("H","N","R")
MAXBYTES=8*1024*1024
INPUTS={k:raw.OUT/(k+"_train.json") for k in ["requests","answers","inventory","catalog"]}

def pins():
    targets=[Path(__file__),DOC,Path(raw.__file__),Path(guard.__file__),Path(st.__file__),*INPUTS.values()]
    return {str(f.relative_to(ROOT)):st.sha(f) for f in targets}

def load(p):return json.loads(Path(p).read_bytes())
def hx(z):
    return hashlib.sha256(json.dumps(z,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
def normalize(q):return " ".join(q.casefold().strip().removesuffix(";").split())
def quote(s):
    assert re.fullmatch("[a-zA-Z_][a-zA-Z_0-9]*",s) and not s.lower().startswith("sqlite_"),s
    return '"'+s+'"'
def affinity(s):
    s=s.upper()
    if "INT" in s:return "INTEGER"
    if any(k in s for k in ["CHAR","CLOB","TEXT"]):return "TEXT"
    if "BLOB" in s or not s:return "BLOB"
    if any(k in s for k in ["REAL","FLOA","DOUB"]):return "REAL"
    return "NUMERIC"

def construct(db,catalog,salt="970"):
    original=list(map(str.lower,catalog["originals"]))
    if any(not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*",t) or t.startswith("sqlite_") for t in original):return None,"table"
    keys=defaultdict(list)
    for j,(cols,labels) in enumerate(zip(catalog["columns"],catalog["fields"],strict=True)):
        if len(labels)!=len(set(map(normalize,labels))):return None,"gloss"
        for col,t in cols:
            name=col.lower()
            if not re.fullmatch("[a-z_][a-z_0-9]*",name) or name.startswith("sqlite_"):return None,"field"
            if name in original:return None,"collision"
            keys[name].append((j,t))
    if not 3<=len(keys)<=90:return None,"cardinality"
    if len(set(original))!=len(original):return None,"table"
    if any(re.fullmatch(r"t\d+|c\d\d",k) for k in [*original,*keys]):return None,"ambiguous"
    groups=defaultdict(list)
    for key,properties in keys.items():groups[tuple(properties)].append(key)
    order=sorted(keys,key=lambda k:hx([salt,db,k]))
    old={k:f"c{i+1:02d}" for i,k in enumerate(order)}
    switch=old.copy();fresh=old.copy()
    moved=[]
    for signature,names in groups.items():
        if len(names)==1:continue
        g=sorted(names,key=lambda k:hx([salt,"shuffle",db,k]))
        for key,other in zip(g,g[1:]+g[:1],strict=True):
            assert keys[key]==keys[other] and key!=other
            switch[key]=old[other]
            moved.append(key)
    if not moved:return None,"no group"
    # Previously unused legal codes use a distinct letter, and retain the two-digit format.
    for k in moved:fresh[k]="n"+switch[k][1:]
    if set(fresh.values())&(set(original)|set(keys)):return None,"namespace"
    assert len(set(fresh.values()))==len(keys)
    assert set(old.values())==set(switch.values())
    assert set(moved)=={k for k in keys if switch[k]!=old[k]}=={k for k in keys if fresh[k]!=old[k]}
    for j,cols in enumerate(catalog["columns"]):
        assert sorted((old[n.lower()],t) for n,t in cols)==sorted((switch[n.lower()],t) for n,t in cols)
    return dict(H=old,N=fresh,R=switch),None

def declarations(catalog,labels):
    parts=[]
    for table,cols,names in zip(catalog["originals"],catalog["columns"],catalog["fields"],strict=True):
        # A displayed physical code never shares its row with the original SQL spelling unless the human gloss is identical.
        rendered=[f"{labels[n.lower()]} = {label} [{kind}]" for (n,kind),label in zip(cols,names,strict=True)]
        parts.append(table+"("+", ".join(rendered)+")")
    return "\n".join(parts)

# Reference rewrite. It does not run on model SQL for the raw score.
TOKEN=re.compile(r"""'(?:(?:'')|[^'])*'|"(?:(?:"")|[^"])*"|[A-Za-z_][A-Za-z_0-9]*|[0-9]+(?:\.[0-9]+)?|\s+|.""",re.S)
SPECIAL=frozenset("select distinct as from join on where group order by in desc asc not like between is null and or having limit offset except union intersect all inner outer left right cross case when then else end exists collate with".split())
def reference(q,labels):
    tokens=TOKEN.findall(q)
    assert "".join(tokens)==q
    indices=[i for i,t in enumerate(tokens) if not t.isspace()]
    for step,i in enumerate(indices):
        key=tokens[i].lower()
        prev=tokens[indices[step-1]].lower() if step else ""
        succ=tokens[indices[step+1]] if step+1<len(indices) else ""
        if key.startswith('"'):
            if key[1:-1] in labels:raise ValueError("double quote")
            continue
        if key in labels and prev not in ("from","join","as") and succ not in (".","("):
            if key in SPECIAL and prev!=".":raise ValueError("reserved")
            tokens[i]=labels[key]
    return "".join(tokens)

def abstract(q):
    return " ".join(("?" if t.startswith(("'",'"')) or t[0].isdigit() else t.lower())
              for t in TOKEN.findall(q) if not t.isspace() and t!=";")

def rewrite(source,dest,q):
    """Rebind only physical code tokens. Preserve literals and arbitrary unrelated syntax."""
    mapping={v:dest[k] for k,v in source.items()}
    assert len(mapping)==len(source)
    out=[]
    for t in TOKEN.findall(q):
        if t.lower() in mapping:out.append(mapping[t.lower()])
        elif t[:1]=='"' and t[1:-1].lower() in mapping:out.append('"'+mapping[t[1:-1].lower()]+'"')
        else:out.append(t)
    return "".join(out)

def checkguard():
    assert hasattr(sqlite3.Connection,"setlimit"),"need Python >= 3.11 on CPU"
    guard.test()

def writecopy(path,source,catalog,labels,subset=None):
    # Only internal static SQL using checked identifiers and a closed set of SQLite affinities.
    with closing(sqlite3.connect(path)) as out:
        out.execute("PRAGMA trusted_schema = OFF")
        for name,cols in zip(catalog["originals"],catalog["columns"],strict=True):
            schema=source.execute("SELECT name,type FROM pragma_table_info(?) ORDER BY cid",(name,)).fetchall()
            assert [k.lower() for k,t in schema]==[c.lower() for c,t in cols]
            safe=quote(name)
            field_defs=", ".join(quote(labels[k.lower()])+" "+affinity(t) for k,t in schema)
            out.execute("CREATE TABLE "+safe+" ("+field_defs+")")
            rows=source.execute("SELECT * FROM "+safe).fetchall()
            if subset is not None:
                rows=[r for j,r in enumerate(rows) if int(hx([subset,name,j])[:6],16)%5!=0]
            stmt="INSERT INTO "+safe+" VALUES ("+",".join("?" for _ in schema)+")"
            out.executemany(stmt,rows)
            stored=out.execute("SELECT * FROM "+safe).fetchall()
            if stored!=rows:raise ValueError("different data")
        out.commit()

def close_db(c):c.close()
@contextmanager
def worlds(archive,db,meta,catalog,maps,subset=None):
    assert archive.getinfo(raw.dbpath(db)).file_size<=MAXBYTES
    with tempfile.TemporaryDirectory(prefix="cx970.") as t,ExitStack() as stack:
        folder=Path(t)
        file,digest=raw.extract(archive,db,folder)
        assert meta["sha"]==digest
        init=stack.enter_context(closing(raw.connect(file)))
        if list(init.execute("SELECT name FROM sqlite_master WHERE type IN ('view','trigger')")):
            raise ValueError("stored object")
        out={"source":init}
        for v in REV:
            path=folder/("generated_"+v+".sqlite")
            writecopy(path,init,catalog,maps[v],subset)
            out[v]=stack.enter_context(closing(raw.connect(path)))
        for conn in out.values():
            guard.bounded(conn)
            assert conn.execute("PRAGMA query_only").fetchone()==(1,)
        try:yield out
        finally:guard.stored_objects.cache_clear()

def result(conn,sql):
    flag,tables,rows=guard.run_sql(conn,sql)
    return (flag,rows) if flag=="ok" else (flag,None)
def evaluate(conn,sql,gold,ordered):
    flag,rows=result(conn,sql)
    return dict(code=flag,executed=int(rows is not None),exact=int(guard.equal(gold,rows,ordered)))
def assess(db,question,rid,ans,conns,maps):
    original=ans["query"].strip().removesuffix(";").strip()
    if not ans["relations"]:return None,"source_compile"
    if any(w in original for w in ["--","/*","[",chr(96),";"]):return None,"syntax"
    ordered=bool(re.search(r"\border\s+by\b",original,re.I))
    flag,gold=result(conns["source"],original)
    if gold is None:return None,"source_"+flag
    try:targets={v:reference(original,maps[v]) for v in REV}
    except ValueError as exc:return None,str(exc)
    for v,sql in targets.items():
        q=normalize(sql)
        if q!=normalize(rewrite(maps["H"],maps[v],targets["H"])):return None,"inconsistent"
        outcome=evaluate(conns[v],sql,gold,ordered)
        if not outcome["exact"]:return None,"result_"+outcome["code"]
    stats={v:evaluate(conns[v],targets["H"],gold,ordered) for v in ("N","R")}
    if not stats["R"]["executed"]:return None,"reuse_unavailable"
    affected=targets["H"]!=targets["R"]
    silent=affected and not stats["R"]["exact"]
    if not affected:assert stats["N"]["exact"] and stats["R"]["exact"]
    identity=hx([db,rid,normalize(original)])
    return dict(db=db,key=identity,id=rid,question=question,targets=targets,source=original,
                shape=abstract(original),group=hx([db,normalize(original)]),ordered=ordered,
                affected=affected,silent=silent,fails=not stats["N"]["executed"],naive=stats,
                changed_and_rejected=bool(silent and not stats["N"]["executed"]),
                empty=not gold,nrows=len(gold),joins=len(ans["relations"])),None

def material():
    return {k:load(p) for k,p in INPUTS.items()}

def census():
    checkguard()
    sources=pins()
    assert st.sha(raw.SRC)=="00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b"
    bundle=material()
    by=defaultdict(list)
    for i,db,q in bundle["requests"]:by[db].append((i,q))
    assert len(by)==140 and sum(map(len,by.values()))==7000
    report={};accepted={};excluded=Counter()
    with zipfile.ZipFile(raw.SRC) as a:
        for meta in bundle["inventory"]:
            db=meta["db"]
            catalog=bundle["catalog"][db]
            maps,reason=construct(db,catalog)
            if meta["mismatch"]:reason="metadata"
            if a.getinfo(raw.dbpath(db)).file_size>MAXBYTES:reason="size"
            if reason:
                excluded[reason]+=1;report[db]=dict(excluded=reason);continue
            pos=[];issues=Counter()
            try:
                with worlds(a,db,meta,catalog,maps) as conns:
                    for i,question in by[db]:
                        row,err=assess(db,question,i,bundle["answers"][str(i)],conns,maps)
                        if err:issues[err]+=1
                        else:pos.append(row)
            except ValueError as exc:
                if str(exc) not in ("stored object","different data"):raise
                excluded[str(exc)]+=1;report[db]=dict(excluded=str(exc));continue
            unique=set();qs=set();kept=[]
            for row in sorted(pos,key=lambda x:hx(["970-select",x["key"]])):
                if row["shape"] is None or row["group"] in unique or normalize(row["question"]) in qs:continue
                unique.add(row["group"]);qs.add(normalize(row["question"]));kept.append(row)
            flags={k:sum(q[k] for q in kept) for k in ("affected","silent","empty","changed_and_rejected","fails")}
            report[db]=dict(n=len(by[db]),eligible=len(pos),issues=dict(issues),groups=len(kept),
                             shapes=len({q["shape"] for q in kept}),**flags)
            accepted[db]=dict(catalog=catalog,maps=maps,rows=kept,meta=meta)
            print(db,len(kept),flags["changed_and_rejected"],"of",len(by[db]),dict(issues),flush=True)
    print("accepted",len(accepted),"excluded",dict(excluded),flush=True)
    for k in (12,16,20,24,28,32):
        useful=[report[d] for d in accepted if report[d]["groups"]>=k]
        print("groups",k,len(useful),"silent & rejected counts",sum(z["changed_and_rejected"] for z in useful),
              "db>=4",sum(z["changed_and_rejected"]>=4 for z in useful),flush=True)
    assert sources==pins()
    st.export(OUT/"census.json",dict(sources=sources,zipsha=st.sha(raw.SRC),job=os.environ["SLURM_JOB_ID"],
              accepted=accepted,report=report,excluded=dict(excluded)))
if __name__=="__main__":census()
