"""Seal all historical policies before HotpotQA assessment."""
import json
import os
from pathlib import Path

import numpy as np

from rank2 import hotpot_calibrate as hc, hotpot_law as law, hotpot_panel as p
from rank2 import hotpot_decision as d, hotpot_diagnostics as diag


def fit(train,test,history):
    report,picks=d.fit(train,test,history)
    train["order"]=test["order"]=seq=np.array(report["order"])
    print("priorities fixed",flush=True)
    y=history["answers"]
    calibration,trained=hc.fit(train,test,y,p.TAGS)
    assert calibration["order"]==report["order"]
    for i,g in enumerate(p.MODES):
        for k in (4,8):
            model=trained.picks[g][k]
            for z in p.ARMS:
                assert np.array_equal(picks[g+z+str(k)],model["max/"+z]*2+i)
    ids=trained.picks["o"][8]["plurality"]
    assert np.all(picks["vote_o"]==2*ids[:,None]+1)
    assignment=law.fit(train,test,y,p.TAGS,seq)
    assert law.verify_certificate(assignment.receipt)
    report.update(calibration=calibration,assignment=assignment.receipt,
                  costs=diag.costs(test,seq),frequencies=diag.frequencies(picks))
    return report,(picks,trained,assignment)


def prepare():
    paths=p.pins()
    train,test=p.read()
    assert paths==p.pins()
    history=p.grades(train,True)["em"]
    report,actions=fit(train,test,history)
    assert paths==p.pins()
    return dict(pins=paths,**report),(train,test,history,actions)


def replay():
    digest=p.sha(p.LOCK)
    signed=json.loads(p.LOCK.read_bytes())
    assert signed["pins"]==p.pins() and signed["job"].isdigit()
    fresh,private=prepare()
    assert signed==dict(fresh,job=signed["job"]) and p.sha(p.LOCK)==digest
    assert law.verify_certificate(signed["assignment"])
    return digest,signed,private


def main():
    if not __debug__ or p.LOCK.exists():
        raise RuntimeError("need assertion checks and a fresh lock")
    job=os.environ["SLURM_JOB_ID"]
    target=Path(os.environ["RANK_PRIVATE"])/p.LOCK.name
    report,_=prepare()
    record=dict(report,job=job)
    assert not target.exists() and report["pins"]==p.pins()
    p.gen.atomic(target,record)
    assert json.loads(target.read_bytes())==record
    print("PASS",report["predictions"],report["bounds"],flush=True)


if __name__=="__main__":
    main()
