"""Read-only reconciliation of Paper 2 submissions. Run in the dedicated tree."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re,subprocess,sys


ROOT=Path(__file__).resolve().parents[1]
LOG=ROOT/".bench/rank2/logs"
START="2026-12-31T04:30:00"  # scheduler's local time in Georgia
TAGS={"COMPLETED","CANCELLED","FAILED","TIMEOUT","NODE_FAIL","OUT_OF_MEMORY","PREEMPTED"}
KNOWN={("2026-12-31T10:45:16Z","rank2-robust-roles")}


def submissions():
    path=LOG/"submissions"
    records={}
    queued={}
    for line in path.read_text().splitlines():
        match=re.fullmatch(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ) (rank2-[a-z0-9-]+) ([a-f0-9]+)(?: .*)?",line)
        if not match:
            continue  # Continuation of a multiline submitted command.
        time,name,value=match.groups()
        k=(time,name)
        if len(value)==40:
            assert k not in queued
            queued[k]=value
        else:
            assert value.isdigit() and value not in records and k in queued
            records[value]=dict(tag=name,start=time,revision=queued.pop(k))
    return records,queued


def fetch():
    q=subprocess.check_output(["squeue","-rh","-u",subprocess.check_output(["whoami"],text=True).strip(),
                               "-o","%i|%j|%T|%L"],text=True)
    s=subprocess.check_output(["sacct","-XnP","-S",START,
                               "-o","JobID,JobName,State,ElapsedRaw,ExitCode"],text=True)
    queue={k:(tag,state,duration) for k,tag,state,duration in
           (line.split("|") for line in q.splitlines() if "|rank2-" in line)}
    records={}
    for line in s.splitlines():
        if "|rank2-" not in line:
            continue
        jid,tag,state,duration,exit_code=line.split("|")
        assert jid not in records
        records[jid]=dict(tag=tag,state=state,seconds=int(duration),exit=exit_code)
    return queue,records


def main():
    submitted,waiting=submissions()
    ledger=(ROOT/"PAPER_2_LEDGER.md").read_text()
    queue,sacct=fetch()
    summary=dict(utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 states=dict(Counter(v["state"] for v in sacct.values())),
                 submitted=len(submitted),accounted=len(sacct),active=len(queue))
    gaps={"no_id":[k for k in waiting if k not in KNOWN],
          "no_receipt":sorted((set(queue)|set(sacct))-set(submitted)),
          "no_ledger":[k for k in submitted if not re.search(r"\b"+k+r"\b",ledger)],
          "no_accounting":sorted(set(submitted)-set(sacct)),
          "no_log":[],"conflict":[]}
    issues={}
    active={}
    for k,info in sacct.items():
        tag=info["tag"]
        if submitted.get(k,{}).get("tag")!=tag:
            gaps["conflict"].append(k)
        if info["state"] in TAGS:
            if not (LOG/f"{tag}-{k}.log").is_file():
                gaps["no_log"].append(k)
            if k in queue or (info["state"]=="COMPLETED" and info["exit"]!="0:0"):
                gaps["conflict"].append(k)
            if info["state"]!="COMPLETED":
                issues[k]=info
        elif k in queue:
            t,state,duration=queue[k]
            if tag!=t or info["state"]!=state:
                gaps["conflict"].append(k)
            active[k]=dict(tag=tag,state=state,left=duration)
        else:
            gaps["conflict"].append(k)
    result=dict(summary=summary,gaps=gaps,known_no_id=[k for k in waiting if k in KNOWN],
                active=active,terminal_exceptions=issues)
    print(json.dumps(result,indent=2))
    return 1 if any(gaps.values()) else 0


if __name__=="__main__":
    sys.exit(main())
