"""NQ development. Isolate the contribution of a verdict in the calibrated selector."""
from pathlib import Path
import json,os
import numpy as np
from rank2 import bag_compare as bc, veto_nq as v
from rank2.bag_compare import p,ha,sha,ROOT,save,token

DIR=ROOT/"rank2/evidence"
PRE=DIR/"veto_nq.json"
EXTRA=DIR/"bag_assessment.json"


def pins():
    paths=[Path(__file__),Path(v.__file__),Path(bc.__file__),EXTRA,PRE,bc.MAIN,p.LOCK]
    return {str(f.resolve().relative_to(ROOT)):sha(f) for f in paths}


def aligned(a,b):
    _,ids=bc.stage.enrollment()
    sel=np.array(ids["select"])
    x,z={},{}
    for tag in p.DIRECT:
        raw,proof=bc.score.process(tag)
        assert proof==json.loads(bc.score.report(tag).read_bytes())
        for k in "bu":
            assert proof["cells"][k]["parity"]["pearson"]>=.98
            x[k+"/"+tag],z[k+"/"+tag]=raw[k][0][sel],raw[k][0][~sel]
        for k in "qe":
            x[k+"/"+tag],z[k+"/"+tag]=a.scores["c"+k][tag],b.scores["c"+k][tag]
    for take,d in ((sel,a),(~sel,b)):
        assert np.array_equal(np.array(ids["indices"])[take],d.index)
        assert np.array_equal(np.array(ids["groups"])[take],d.groups)
    bank=lambda d,s:v.bank(d.groups,d.answers["c"],d.passage["e"],s)
    return bank(a,x),bank(b,z)


def fit(train,y,test,tags):
    assert not set(train.groups)&set(test.groups)
    seq,mu=v.reliability(y,train.groups)
    features,_=v.features(train,seq,mu)
    w=v.weights(train.groups)*len(y)
    old=v.fit(train,y,test)
    base=old[1]
    simple=v.logistic(features,y[:,seq],w)
    models={k:v.logistic(v.richer(train,seq,features,k),y[:,seq],w) for k in test.scores}
    result={}
    for size in [4,len(seq)]:
        menu=seq[:size]
        xx,_=v.features(test,menu,mu)
        actions={}
        for k,model in models.items():
            hx=v.richer(test,menu,xx,k)
            e=models["e/"+k.split("/")[1]]
            prob=model(hx)
            actions["full/"+k]=menu[prob.argmax(1)]
            actions["core/"+k]=menu[prob[:,:4].argmax(1)]
            actions["swap/"+k]=menu[e(hx).argmax(1)]
            actions["max/"+k]=menu[test.scores[k][:,menu].argmax(1)]
            if size==len(seq):
                for name in ["full/","max/"]:
                    assert np.array_equal(actions[name+k],base[name+k])
        actions["learned"]=menu[simple(xx).argmax(1)]
        if size==len(seq):
            assert np.array_equal(actions["learned"],base["learned"])
            for k in ("cheap","H","A","B","veto/cheap","pair/cheap","containment","plurality","supported_plurality"):
                actions[k]=base[k]
        result[size]=actions
    return seq,result


def columns(y,acts,tags):
    levels={}
    width=max(acts)
    for k,picks in acts.items():
        levels[k]=v.pooled({key:v.take(y,a) for key,a in picks.items()},tags)
    post=levels[width]
    pre=levels[4]
    z={"four/"+k:a for k,a in pre.items()}
    z.update({"all/"+k:a for k,a in post.items()})
    delta={k:post[k]-a for k,a in pre.items()}
    z.update({"change/"+k:a for k,a in delta.items()})
    for key,values in (("all",post),("four",pre),("change",delta)):
        for k in values:
            z[key+"/full/e-"+k]=values["full/e"]-values[k]
        for k in "qbu":
            z[key+"/swap/e-"+k]=values["swap/e"]-values["swap/"+k]
    for k in "qeub":
        z["release/"+k]=post["full/"+k]-post["core/"+k]
        z["rerank/"+k]=post["core/"+k]-pre["full/"+k]
        assert np.allclose(delta["full/"+k],z["release/"+k]+z["rerank/"+k])
        z["refit/"+k]=post["full/"+k]-post["swap/"+k]
        if k=="e":
            assert np.all(z["refit/e"]==0)
    return z


def main():
    source=pins()
    orig=json.loads(PRE.read_bytes())
    ext=json.loads(EXTRA.read_bytes())
    assert ext["pins"]==bc.provenance()
    assert all(sha(ROOT/k)==v for k,v in orig["pins"].items())
    a,b,digest,lock=p.assess()
    assert sha(p.LOCK)==digest==orig["forecast"]==ext["forecast"]
    assert orig["assessment"]==sha(bc.MAIN)
    pri,test=aligned(a,b)
    seq,res=fit(pri,a.y["c"],test,p.DIRECT)
    width=len(seq)
    assert seq.tolist()==lock["selection"]["c"]["order"]
    for tag in p.DIRECT:
        for k in "qebu":
            arr=np.column_stack([res[size]["max/"+k+"/"+tag] for size in (4,width)])
            assert token(arr)==ext["actions"][k][tag]
    actions={str(k):{name:token(x) for name,x in row.items()} for k,row in res.items()}
    w,d=ha.weights(b.groups)
    outcomes={}
    for k,y in b.grades["c"].items():
        z=columns(y,res,p.DIRECT)
        outcomes[k]=ha.columns(z,w,d)
    for k in ("H","A","cheap","learned","full/e","full/q","max/e","max/q","containment","plurality"):
        assert all(abs(outcomes[p.METRIC]["all/"+k][i]-a)<1e-8 for i,a in orig["means"][k].items())
    by_judge={}
    for tag in p.DIRECT:
        picks={n:{k:x for k,x in row.items() if k.split("/")[-1] not in p.DIRECT or k.endswith("/"+tag)}
               for n,row in res.items()}
        by_judge[tag]=ha.columns(columns(b.y["c"],picks,[tag]),w,d)
    assert pins()==source
    out=dict(job=os.environ["SLURM_JOB_ID"],pins=source,actions=actions,metrics=outcomes,
             judges=by_judge,seed=ha.SEED,draws=ha.DRAWS)
    save(Path(os.environ["RANK_PRIVATE"])/"nq_calibrate.json",out)
    print("PASS",outcomes[p.METRIC]["all/full/e-learned"])


if __name__=="__main__":
    main()
