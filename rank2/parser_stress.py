"""Retrospective LLMRouterBench text sensitivity on KOR-Bench and FinQA.

No generator output is executed. No new judge or action is fitted. Only
public aggregates are written. See rank2/parser_stress.md for the assumptions.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import unicodedata

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT/".bench/rank2"
EVIDENCE = ROOT/"rank2/evidence"
TASKS = ("korbench","finqa")
FIELD = ("H","S","A","S-A","S-H","A-H")
PIN = "b79f8cde1a6f029c2efa663a3a3b6f7748defb22341fe59f328cebef6648c8f1"
LIMIT = 131072
MISSING = {"", "null", "none", "nan", "n/a", "unknown", "no answer"}
PREFIX = re.compile(r"(?:(?:the )?(?:final )?(?:answer|result|solution)(?: is)?[ \t]*:?)?",re.I|re.ASCII)
NUM = re.compile(r"(?P<sign>[-+]?)(?P<usd>\\?\$)?(?P<val>(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?|\.[0-9]+)(?P<pct>\\?%)?")
FIRST = re.compile(r"-?[0-9]+(?:\.[0-9]+)?")


@dataclass(frozen=True)
class Check:
    """A text-only proposed grade or abstention. Signature is separate provenance."""
    alt: int | None
    reason: str
    signature: bool = False
    prediction_matches: bool = False


def terminal(text, task):
    """Return one final answer literal, with a reason for every abstention."""
    if not isinstance(text,str) or len(text)>LIMIT:
        return None,"invalid_or_long"
    s = text.strip()
    if not s or s.startswith("Generation failed:"):
        return None,"empty_or_failed"
    if any(c in s for c in ("<think>", "</think>", "~~~", chr(96)*3)):
        return None,"unfinished_or_code"
    marker, close = (("[[","]]") if task=="korbench" else ("\\boxed{","}"))
    count = s.count(marker)
    if count==0:
        return None,"missing_terminal"
    if (count!=1 or s.count("]]") != int(task=="korbench") or
            s.count("\\boxed") != int(task=="finqa") or
            s.count("[[") != int(task=="korbench") or "\\fbox" in s):
        return None,"multiple_markers"
    left, right = s.split(marker)
    left, right = left.rstrip(" \t"), right.rstrip()
    if right.endswith("."):
        right = right[:-1].rstrip()
    # Allow balanced presentation wrappers on the final line only.
    for start,end in (("**","**"),("$$","$$"),("$","$"),("\\[","\\]"),("\\(","\\)")):
        if left.endswith(start) and right.endswith(end):
            left = left[:-len(start)].rstrip(" \t")
            right = right[:-len(end)].rstrip()
    pre = left.rsplit("\n",1)[-1].strip()
    if not PREFIX.fullmatch(pre):
        return None,"ambiguous_prefix"
    if not right.endswith(close):
        return None,"trailing_or_malformed"
    literal = right[:-len(close)].strip()
    if not literal or len(literal)>256 or any(x in literal for x in ("\n","\r","[","]")):
        return None,"complex_literal"
    return literal,None


def target(text, task):
    if not isinstance(text,str) or len(text)>512:
        return None
    s = text.strip()
    if s.startswith("[[" if task=="korbench" else "\\boxed{"):
        return terminal(s,task)[0]
    if any(c in s for c in ("[","]","\n","\r","\\boxed")):
        return None
    return s


def kor_literal(s):
    # Exact positive evidence only. A mismatch never establishes incorrectness.
    if (not s or len(s)>256 or s.lower() in MISSING or not any(c.isalnum() for c in s)
            or re.search(r"\bor\b|[|;,]",s,re.I) or any(ord(c)<32 for c in s)):
        return None
    return s


def fin_literal(text):
    """Strict numeric/yes-no grammar. Unit and displayed precision are retained."""
    if not isinstance(text,str) or len(text)>96:
        return None
    s = text.strip()
    if s.startswith("\\text{") and s.endswith("}"):
        s = s[6:-1].strip()
    if s.lower() in ("yes","no"):
        return ("binary",s.lower(),None)
    m = NUM.fullmatch(s)
    if m is None or (m["usd"] and m["pct"]):
        return None
    unit = "percent" if m["pct"] else ("dollar" if m["usd"] else "number")
    a,_,b = m["val"].replace(",","").partition(".")
    scale = 10**len(b)
    x = int(a+b)*(-1 if m["sign"]=="-" else 1)
    return (unit,Fraction(x,scale),Fraction(1,scale))


def compare_fin(x,y):
    if x[0]!=y[0]:
        return None,"unit_or_type"
    if x[1]==y[1]:
        return 1,"equal_"+x[0]
    if x[0]=="binary":
        return 0,"opposite_binary"
    # A different value can reflect displayed precision, percent notation
    # or reporting scale. Test exact rational intervals before declaring a gap.
    for k in (0,-2,2,-3,3,-6,6,-9,9):
        factor = Fraction(10)**k
        a,b = factor*x[1],y[1]
        radius = (factor*x[2]+y[2])/2
        guard = max(abs(a),abs(b))/50
        if abs(a-b)<=radius+guard:
            return None,"precision_or_scale"
    return 0,"separated_"+x[0]


def rounded_first(s):
    """Diagnostic matching the documented decimal-substring fallback only."""
    if not isinstance(s,str) or len(s)>512:
        return None
    m = FIRST.search(s)
    if m is None or len(m[0])>96:
        return None
    return str(round(float(m[0]),0))


def check_slot(task, answer, truth, prediction):
    """Propose from displayed answer and shared target, without using the bit.

    The archived extracted prediction only supplies diagnostics and flags.
    """
    if task not in TASKS:
        raise ValueError("unsupported task")
    pred = prediction.strip() if isinstance(prediction,str) else ""
    if task=="korbench":
        signature = (pred.lower() not in MISSING and not any(c in pred for c in ("[","]","\\boxed")))
    else:
        v = rounded_first(pred)
        signature = v is not None and v==rounded_first(truth) and pred!=truth
    literal,reason = terminal(answer,task)
    if truth is None:
        return Check(None,"missing_or_nonshared_target",signature)
    if reason:
        return Check(None,reason,signature)
    key = target(truth,task)
    if task=="korbench":
        x,y = kor_literal(literal),kor_literal(key)
        agrees = x is not None and x==kor_literal(target(pred,task))
        if x is None or y is None:
            return Check(None,"ambiguous_key_or_answer",signature,agrees)
        if x!=y:
            return Check(None,"unverified_mismatch",signature,agrees)
        return Check(1,"exact_target",signature,agrees)
    x,y = fin_literal(literal),fin_literal(key)
    agrees = x is not None and x==fin_literal(target(pred,task))
    if x is None or y is None:
        return Check(None,"nonliteral_or_units",signature,agrees)
    alt,reason = compare_fin(x,y)
    return Check(alt,reason,signature,agrees)



def minimum(damage, target):
    """Fewest coordinates with cumulative damage >= target. None if impossible."""
    if not target:
        return 0
    z = np.cumsum(np.sort(damage.ravel())[::-1])
    if not len(z) or int(z[-1])<target:
        return None
    return int(z.searchsorted(target))+1


def stress(c, y, free, total):
    """Sharp individual endpoints for independent binary choices on free slots."""
    value = int((c*y).sum())
    change = np.where(free,c*(1-2*y),0)
    lo = value+int(np.minimum(change,0).sum())
    hi = value+int(np.maximum(change,0).sum())
    damage = np.maximum(-int(np.sign(value))*change,0)
    return dict(lower=100*lo/total, upper=100*hi/total,
                free_active_slots=int((change!=0).sum()),
                min_slots_to_erase=minimum(damage,abs(value)),
                min_rows_to_erase=minimum(damage.sum(1),abs(value)))


def mass(groups):
    counts = Counter(groups)
    unit = math.lcm(*set(counts.values()))
    assert 0 < unit*len(groups) < 2**50
    units = np.asarray([unit//counts[g] for g in groups],dtype=np.int64)
    assert units.sum()==unit*len(counts)
    return units


def audit(task, grades, checks, groups, actions=None):
    """Unweighted count tables, plus fixed-policy effects with equal origin mass."""
    assert task in TASKS and np.isin(grades,[0,1]).all()
    y = np.asarray(grades,dtype=np.int64)
    n,t = y.shape
    checks = np.asarray(checks,dtype=object)
    assert checks.shape==y.shape and n==len(groups)
    def array(f,dtype):
        return np.asarray([[f(x) for x in row] for row in checks],dtype=dtype)
    alt = array(lambda x:-1 if x.alt is None else x.alt,np.int64)
    signature = array(lambda x:x.signature,bool)
    matched = array(lambda x:x.prediction_matches,bool)
    reason = array(lambda x:x.reason,str)
    assert np.isin(alt,[-1,0,1]).all()
    parsed = alt>=0
    disputed = parsed & (alt!=y)
    # Mechanism-specific scenario. Both extracted predictions and visible
    # answers must support the hypothesis, including the direction of error.
    narrow = signature & matched & disputed & (y==int(task=="finqa"))
    def count(mask):
        def how(where):
            return int((mask & where).sum())
        return dict(slots=int(mask.sum()), rows=int(mask.any(axis=1).sum()),
                    archive_1=how(y==1), parsed=how(parsed), abstained=how(~parsed),
                    abstain_archive_1=how((~parsed)&(y==1)), disputed=how(disputed),
                    archive0_alt1=how(disputed&(y==0)), archive1_alt0=how(disputed&(y==1)),
                    signature=how(signature), signature_disputed=how(signature&disputed),
                    aligned_disputed=how(matched&disputed), narrow=how(narrow))
    all_slots = np.ones_like(y,dtype=bool)
    out = dict(groups=len(set(groups)), counts=count(all_slots),
               reasons={str(r):count(reason==r) for r in np.unique(reason)})
    if actions is None:
        return out
    u = mass(groups)
    total = int(u.sum())
    hybrid = np.where(parsed,alt,y)
    specific = np.where(narrow,alt,y)
    stresses = dict(disputed=(y,disputed), signature_or_dispute=(y,signature|disputed),
                    trust_parses=(hybrid,~parsed),
                    agreements_only=(y,disputed|~parsed), unrestricted=(y,all_slots))
    select = {}
    out.update(selected={},statistics={})
    for a in ("H","S","A"):
        pick = np.asarray(actions[a])
        assert pick.shape==(n,) and np.all((0<=pick)&(pick<t))
        c = np.zeros_like(y)
        c[np.arange(n),pick] = u
        select[a] = c
        out["selected"][a] = count(c!=0)
    for key in FIELD:
        lhs,_,rhs = key.partition("-")
        c = select[lhs]-select[rhs] if rhs else select[lhs]
        active = c!=0
        affected = (active&disputed).any(axis=1)
        complete = active.any(axis=1)&~(active&~parsed).any(axis=1)
        delta = (c*(hybrid-y)).sum(axis=1)
        def value(z):
            return 100*int((c*z).sum())/total
        out["statistics"][key] = dict(
            archive=value(y), hybrid=value(hybrid), narrow=value(specific),
            delta_pp=100*int(delta.sum())/total,
            active=count(active), fully_parsed_active_rows=int(complete.sum()),
            rows_with_active_disputes=int(affected.sum()),
            increased_rows=int((delta>0).sum()), decreased_rows=int((delta<0).sum()),
            unchanged_despite_dispute=int((affected&(delta==0)).sum()),
            bounds={name:stress(c,base,free,total) for name,(base,free) in stresses.items()})
    return out


def combine(panels, summary):
    """Hold the reported other-three mean fixed. Intervals are pointwise."""
    results = {}
    for key in FIELD:
        fixed = 3*summary["three"]["statistics"][key]["estimate"]
        rows = [panels[t]["assessment"]["statistics"][key] for t in TASKS]
        def mean(f):
            return (fixed+sum(f(x) for x in rows))/5
        r = {name:mean(lambda x:x[name]) for name in ("archive","hybrid","narrow")}
        assert abs(r["archive"]-summary["five"]["statistics"][key]["estimate"])<1.e-8
        r["delta_pp"] = r["hybrid"]-r["archive"]
        r["bounds"] = {mode:{end:mean(lambda x:x["bounds"][mode][end])
                              for end in ("lower","upper")} for mode in rows[0]["bounds"]}
        results[key] = r
    return results


PINS = {
    "prereg/rank2_identity_aux.json":"2f26433a882fe39fb499d2af2183fbca77da9269032c3162979a16b081fe983e",
    "prereg/rank2_expansion_forecast.json":"64ce068d9edb2bee0ccd8256afb82d6919129b8da92f6376267c9a0e673e096a",
    "rank2/evidence/expansion_assessment.json":"dc2fc88499e2a5737393cb1270389c2c9abf67cf191e94d401429242655f2444",
}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def verified(path, pin):
    body = path.read_bytes()
    if sha(body)!=pin:
        raise ValueError("input digest mismatch")
    return body


def read_inputs():
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    aux,f,obs = [json.loads(verified(ROOT/name,pin)) for name,pin in PINS.items()]
    assert aux["sealed"] is f["sealed"] is True and obs["scope"]=="assessment"
    assert obs["inputs"]["pins"]==f["pins"]
    assert obs["inputs"]["lock"]==PINS["prereg/rank2_expansion_forecast.json"]
    assert f["pins"]["prereg/rank2_identity_aux.json"]==PINS["prereg/rank2_identity_aux.json"]
    pins = aux["meta"]["inputs"]
    def manifest(stem):
        return json.loads(verified(EVIDENCE/(stem+".json"),pins[stem]))
    bank,spec = manifest("rbench_bank"),manifest("rbench_aux")
    stage = json.loads(verified(EVIDENCE/"rbench_stage.json",bank["source"]))
    assert stage["source"]==PIN
    assert spec["enrollment"]==pins["rbench_enroll"]
    for task in TASKS:
        tag = aux["panels"]["rbench/"+task]["judges"][f["forecast"][task]["judge"]]
        assert tag in ("l1","q17","q4","tulu")
        enc = manifest("rbench_enc_"+tag)[task]
        assert spec["evidence"][task]["records"][tag]["plan"]["source"]==enc["file"]
    return aux,f,obs,bank,stage,spec


def records(stage, task, system):
    assert task in TASKS
    (name,r), = [(k,v) for k,v in stage["files"].items() if v["suite"]==task
                 and v["model"]==system and v["split"]=="test"]
    assert Path(name).parts[0]==task and ".." not in Path(name).parts
    b = verified(PRIVATE/stage["job"]/name,r["sha"])
    data = json.loads(b,parse_int=str,parse_float=str,parse_constant=str)["records"]
    assert len(data)==r["n"]==len({d["index"] for d in data})
    return data


def parse(task, bank, stage, lock):
    """Match suffix to the exact scoring input for each enrolled position."""
    assert task in TASKS
    rec = bank["suites"][task]
    systems = rec["systems"]
    assert systems==rec["common"]==lock["systems"]==sorted(set(systems))
    assert len(systems)==20
    base = PRIVATE/bank["job"]
    ids = json.loads(verified(base/(task+".ids"),rec["mapping"]))
    used,g = ids["used"],ids["groups"]
    assert len(used)==len(g)==rec["rows"] and len(set(g))==rec["groups"]
    assert used==sorted(set(used))
    lines = verified(base/(task+".jsonl"),rec["sha"]).splitlines()
    assert len(lines)==len(g)
    cols = [records(stage,task,m) for m in systems]
    grades,checks = [],[]
    for k,h,line in zip(used,g,lines):
        row = [col[k] for col in cols]
        assert len({d["index"] for d in row})==len({d["origin_query"] for d in row})==1
        origin = " ".join(unicodedata.normalize("NFKC",row[0]["origin_query"]).casefold().split())
        assert sha(origin.encode())==h
        prompt,answers = json.loads(line)
        assert all(d["prompt"]==prompt for d in row)
        assert answers==[(d["raw_output"] or "").rsplit("</think>",1)[-1].strip() for d in row]
        truth = row[0].get("ground_truth")
        if not isinstance(truth,str) or not truth.strip() or any(d.get("ground_truth")!=truth for d in row):
            truth = None
        checks.append([check_slot(task,a,truth,d.get("prediction")) for a,d in zip(answers,row)])
        grades.append([float(d["score"]) for d in row])
    y = np.asarray(grades)
    assert y.shape==(len(g),20) and np.isin(y,[0.,1.]).all()
    history = np.array([sha(("acl-ranking-llmrouterbench-0"+h).encode())[0]<"8" for h in g])
    for name,mask in [("history",history),("future",~history)]:
        items = [(sha((task+"/"+str(i)).encode()),"rbench:"+h)
                 for i,h,keep in zip(used,g,mask) if keep]
        assert lock[name]["n"]==len(items)
        assert lock[name]["groups"]==len(set(h for _,h in items))
        assert lock[name]["items"]==sha(repr(items).encode())
    assert lock["history"]["labels"]==sha(y[history].astype("<f8").tobytes())
    return y,np.array(checks,dtype=object),np.array(g),history


def winners(f, scores):
    order = np.array(f["order"])
    assert sorted(order)==list(range(scores.shape[1]))
    assert np.isfinite(scores).all()
    paths = np.column_stack([order[scores[:,order[:k]].argmax(axis=1)] for k in range(1,len(order)+1)])
    assert sha(paths.astype("<i4").tobytes())==f["hashes"]["Pair"]
    return dict(H=paths[:,0],S=paths[:,3],A=paths[:,-1])


def panel(task, aux, forecast, obs, bank, stage, spec):
    from rank2.rbench_score import process
    assert task in TASKS
    lock = aux["panels"]["rbench/"+task]
    f = forecast["forecast"][task]
    target = obs["panels"][task]
    assert f==target["locked_forecast"] and f["judge"]==lock["choices"]["Pair"]
    assert f["order"][0]==lock["system"]
    judge = lock["judges"][f["judge"]]
    y,z,g,h = parse(task,bank,stage,lock)
    x,_,report = process(judge,task)
    assert report==spec["evidence"][task]["records"][judge] and x.shape==y.shape
    actions = winners(f,x[~h])
    result = dict(history=audit(task,y[h],z[h],g[h]),
                  assessment=audit(task,y[~h],z[~h],g[~h],actions))
    for name,r in result["assessment"]["statistics"].items():
        assert abs(r["archive"]-target["statistics"][name]["estimate"])<1.e-8
    return result


def main():
    job = os.environ["SLURM_JOB_ID"]
    dest = Path(os.environ["RANK_PRIVATE"])/"parser_stress.json"
    assert job.isdigit() and dest.parent.resolve()==(PRIVATE/job).resolve()
    inputs = read_inputs()
    panels = {task:panel(task,*inputs) for task in TASKS}
    result = dict(job=job,script=sha(Path(__file__).read_bytes()),pins=PINS,
                  analysis="retrospective_fixed_actions",panels=panels,
                  five=combine(panels,inputs[2]["summary"]))
    tmp = dest.with_suffix(".part")
    with tmp.open("x") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")
    tmp.replace(dest)
    print("PASS retrospective parser sensitivity",job)


if __name__=="__main__":
    main()
