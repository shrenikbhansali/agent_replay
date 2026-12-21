"""Inspect public Wikidata-derived sequences of distinct, unambiguous revisions before specifying a task."""
from cl_world import ROOT,sha,norm
from collections import defaultdict,Counter
import json
P=ROOT/'external/cl-data/changes/facts.jsonl'
DIGEST='efd033c39847c9a36a40b0bcebc366eff8346bdfee6e99a1caf8d623524947c0'
FIELDS=['P1308','P169','P1037','P6','P35','P286','P488']
def raw():
    assert sha(P)==DIGEST
    data=[json.loads(s)for s in P.read_text().splitlines()]
    assert len(data)==1960
    return data
def candidates(periods,missing=False):
    keep=[]
    groups=Counter()
    for x in raw():
        pid=x['property_pid']
        if pid not in FIELDS:continue
        # Filter disambiguation IDs or malformed strings. No use of a learner.
        clean=lambda v:len(v)<76 and v.strip()==v and not(v.startswith('Q')and v[1:].isdigit())and '\n'not in v and '|'not in v and '='not in v and norm(v)
        sub=x['subject_label']
        if not clean(sub):continue
        years=sorted(x['states'],key=lambda z:z['year'])
        chosen=[]
        if missing:
            for w in years:
                if len(w['objects'])!=1 or len(w['object_qids'])!=1:continue
                if clean(w['objects'][0])and not any(t['object_qids']==w['object_qids']for t in chosen):
                    chosen.append(w)
                    if len(chosen)==len(periods):break
            if len(chosen)!=len(periods):continue
        else:
            for a,b in periods:
                eligible=[w for w in years if a<=w['year']<=b and len(w['objects'])==len(w['object_qids'])==1]
                if eligible:chosen.append(eligible[-1])
            if len(chosen)!=len(periods):continue
        if not all(clean(w['objects'][0])for w in chosen):continue
        names=[w['objects'][0]for w in chosen]
        qids=[w['object_qids'][0]for w in chosen]
        if len(set(map(norm,[*names,sub])))!=len(chosen)+1 or len(set([x['subject_qid'],*qids]))!=len(chosen)+1:continue
        if any(' '+norm(n)+' 'in ' '+norm(sub)+' 'for n in names):continue
        keep.append(dict(fact=x['fact_id'],sub=sub,subject_id=x['subject_qid'],pred=pid,field=x['property_label'],value=names,
                         ids=qids,years=[w['year']for w in chosen],sent=[w['evidence_text']for w in chosen]))
    return keep
def unique(items):
    text=set();ids=set();out=[]
    # Fewer overlap risks first.
    count=Counter(k for x in items for k in [x['subject_id'],*x['ids']])
    for x in sorted(items,key=lambda k:(sum(count[h]for h in [k['subject_id'],*k['ids']]),k['fact'])):
        k=set(map(norm,[x['sub'],*x['value']]))
        q={x['subject_id'],*x['ids']}
        if k&text or q&ids:continue
        text.update(k);ids.update(q);out.append(x)
    return out
def blocks(k):return [(1990+(35*j)//k,1989+(35*(j+1))//k)for j in range(k)]
def support():
    for k in [3,4,5,6,7]:
        for aligned in [True,False]:
            a=candidates(blocks(k),not aligned)
            u=unique(a)
            print(k,'common windows'if aligned else 'individual',blocks(k),len(a),len(u),Counter(x['pred']for x in u),flush=True)
    u=unique(candidates(blocks(4)))
    print('evidence contains expected original',sum(all(y in z and str(t)in z for y,z,t in zip(x['value'],x['sent'],x['years']))for x in u))
    for pid in FIELDS:
        v=[x for x in u if x['pred']==pid]
        if v:print(pid,v[0]['sub'],v[0]['years'],v[0]['sent'][0][:95])
if __name__=='__main__':support()

