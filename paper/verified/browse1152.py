"""Build the offline development viewer. Only the map renderings and numeric outcomes enter the HTML."""
from pathlib import Path
import argparse,json,hashlib,sys
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SRC=ROOT/"results/program/1152"
READER=HERE/"reader"
def get(p):return json.loads(p.read_bytes())
def digest(b):return hashlib.sha256(b).hexdigest()
def bit(x,i):return ((x>>i)&1).astype(float)
def pack():
    q=get(SRC/"render.json");history=get(SRC/"paired.json")
    data=(SRC/"images.json").read_bytes()
    assert digest(data)==q["images_hash"]
    obj=json.loads(data)
    raw=(READER/"outcomes.npz").read_bytes()
    assert digest(raw)==history["outcomes"] and raw==(SRC/"paired.npz").read_bytes()
    z=np.load(READER/"outcomes.npz",allow_pickle=False)
    G=z["G_tests"]
    trials=np.asarray(obj["trials"])
    assert np.array_equal(trials>=0,bit(G,2).reshape(trials.shape))
    ids=np.array([e["images"] for e in obj["examples"]])
    assert ids.shape==(200,4)
    png=np.array([v[0] for v in obj["calls"]])[trials]
    for i in (0,1):
        target=ids[:,[1,3] if i==0 else [3,1]].reshape(-1).repeat(4)
        assert np.array_equal((png==target)&(trials>=0),bit(G,i).reshape(trials.shape))
    assert set(range(len(obj["images"])))==set(ids.ravel())|set(png[trials!=-1])
    obj["flags"]=G.reshape(trials.shape).tolist()
    obj["census"]=z["census"].tolist()
    obj["main"]=int(z["G_index"][71])
    assert obj["main"]==107 and z["G_choice"][1,71]
    obj["casts"]=z["G_choice"].sum(1).tolist()
    opt=z["optimizer"]
    obj["opt"]=np.stack([bit(opt,3)[...,[1,2,5,6]].mean((-1,-2)),bit(opt,0).min(-1).mean(-1),
                         bit(opt,0)[...,[1,2,5,6]].mean((-1,-2)),bit(opt,2).mean((-1,-2))],axis=2).tolist()
    order=np.array([0,1,1,0])
    even=order[:,None]==np.tile(order,2)[None,:]
    def eo(x):
        hit=bit(x,0)
        return np.stack([hit[:,:,even].mean((1,2)),hit[:,:,~even].mean((1,2)),hit.min((2,3)).mean(1)],1)
    def relay(x):
        return np.stack([eo(x[:,0]),eo(x[:,1])],1)
    obj["origin"]=relay(z["wording"]).tolist()
    obj["dest"]=relay(z["students"]).tolist()
    obj["pairs"]=z["pairs"].tolist()
    trial_even=np.array([bin(int(k)).count("1")%2==0 for k in z["attempt"]])
    accepted=z["approval"]
    obj["selection"]=np.stack([accepted[:,:,trial_even].mean(2),accepted[:,:,~trial_even].mean(2),
         accepted.sum(2)],2).tolist()
    obj["changed"]=(accepted[:,0]!=accepted[:,1]).sum(1).tolist()
    assert sum(obj["changed"])==336
    # Human text and dialogue identifiers are absent from the artifact.
    D=z["D_tests"]
    h,v,other,fixed=(bit(D,j).mean(2) for j in range(4))
    obj["dialogue"]=np.stack([h,other,v-h,fixed],axis=2).tolist()
    return obj
def main():
    assert __debug__
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    skeleton=(HERE/"viewer.html.in").read_text(encoding="utf-8")
    data=json.dumps(pack(),sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False)
    assert "</" not in data.replace("</=","") and skeleton.count("__EMBED__")==1
    page=skeleton.replace("__EMBED__",data.replace("<",r"\u003c"))
    for forbidden in ("/storage/","/home/","sbhansali","SLURM","<iframe","<script src=","fetch("):
        assert forbidden not in page
    dest=READER/"explore.html"
    payload=page.encode("utf-8")
    if args.check:assert dest.read_bytes()==payload
    else:
        temp=dest.with_suffix(".tmp")
        temp.write_bytes(payload)
        temp.replace(dest)
    print(len(payload),digest(payload))
if __name__=="__main__":main()
