"""Read-only status and GPU accounting for the 22 Dec Codex campaign.
Run from research with system Python. Optional --save writes a NEW accounting JSON.
"""
import collections,datetime as dt,json,subprocess,re,sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def receipts():
    jobs={};flags=[]
    for path in sorted((ROOT/"logs/checkin1").glob("cx*/receipts.jsonl")):
        prior=None
        for line in path.read_text().splitlines():
            r=json.loads(line)
            if "request" in r:
                if prior:flags.append((path.parent.name,"no receipt",prior))
                prior=r["request"]
            if "accepted" in r:
                assert prior is not None and r["accepted"] not in jobs
                exe=next(x for x in prior if x.endswith(".sh"))
                ix=prior.index(exe)+1
                worker=prior[ix]
                jobs[r["accepted"]]=dict(batch=path.parent.name,command=prior[ix:],wrapper=exe,
                         kind="fit" if exe=="jobs/run.sh" else "check",worker=Path(worker).stem)
                prior=None
        if prior:flags.append((path.parent.name,"no receipt",prior))
    for path in sorted((ROOT/"logs/cx_cpu").glob("cx*/accepted")):
        j=path.read_text().strip().split(";")[0]
        if not j:
            flags.append((path.parent.name,"no receipt"));continue
        assert j not in jobs
        jobs[j]=dict(batch=path.parent.name,kind="CPU",worker=path.parent.name)
    return jobs,flags

def status():
    jobs,flags=receipts()
    # Account by actual scheduler elapsed seconds, including retries.
    res=subprocess.run(["sacct","-X","-nP","-u",os.environ["USER"],"-S","2026-12-22T04:00:00",
        "-o","JobID,JobName%100,State,ExitCode,ElapsedRaw,AllocTres%160,Start,End,NodeList"],check=True,text=True,capture_output=True)
    for line in res.stdout.splitlines():
        j,name,state,code,elapsed,resource,start,end,node=line.split("|")
        if j not in jobs:continue
        q=jobs[j]
        n=sum(int(x.split("=")[1]) for x in resource.split(",") if x.startswith("gres/gpu="))
        if state=="COMPLETED" and q["kind"]=="fit":assert n==1
        q.update(name=name,state=state,code=code,elapsed=int(elapsed),gpu_seconds=n*int(elapsed),
                 tres=resource,local_start=start,local_end=end,node=node)
    current=subprocess.run(["squeue","-h","-u",os.environ["USER"],"-o","%i|%j|%T|%R"],
                           check=True,text=True,capture_output=True)
    for line in current.stdout.splitlines():
        j,name,state,reason=line.split("|",3)
        if j in jobs and "state" not in jobs[j]:
            jobs[j].update(name=name,state=state,reason=reason)
    return dict(asof_utc=dt.datetime.now(dt.timezone.utc).isoformat(),jobs=jobs,flags=flags)

def show(r,full=False):
    by=collections.defaultdict(collections.Counter)
    panel=collections.defaultdict(collections.Counter)
    bugs=[]
    for j,q in r["jobs"].items():
        state=q.get("state","missing")
        by[q["kind"]][state]+=1
        if q["kind"]=="fit":
            key=q["worker"]
            panel[key]["gpu_seconds"]+=q.get("gpu_seconds",0)
            panel[key][state]+=1
        if state not in ["RUNNING","PENDING","COMPLETED","COMPLETING","CONFIGURING"] or (state=="COMPLETED" and q["code"]!="0:0"):
            bugs.append((j,q["batch"],q.get("name"),state,q.get("code")))
    print(r["asof_utc"],len(r["jobs"]),"jobs","%.3f GPU-h"%(sum(q.get("gpu_seconds",0) for q in r["jobs"].values())/3600))
    for kind,n in by.items():print(kind,dict(n))
    if full:
        for key,n in panel.items():print(key,round(n.pop("gpu_seconds")/3600,3),dict(n))
    for problem in r["flags"]+bugs:print(*problem)

if __name__=="__main__":
    data=status()
    show(data,full="--full" in sys.argv)
    if "--save" in sys.argv:
        path=Path(sys.argv[sys.argv.index("--save")+1])
        with path.open("x") as f:json.dump(data,f,sort_keys=True,indent=1)

