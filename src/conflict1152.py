"""Add the distinct conflict-only validity readout to the portable evidence."""
import io,os,json
import packet1152 as core
import numpy as np
from packet1152 import HERE as prior,TARGET,P,load,digest,pins
from pathlib import Path
load(prior,raw=True);load(Path(__file__).resolve(),raw=True)
prev=load(TARGET/"export.json")
old=load(TARGET/"outcomes.npz",raw=True)
assert digest(old)==prev["outcomes"]
z=load(P/"1107/sample.json",prev)
with np.load(io.BytesIO(old),allow_pickle=False) as f:
    arrays=dict(f)
for k,z0 in prev["pins"].items():
    assert pins.setdefault(k,z0)==z0
x=np.array([[[r["change"][k] for k in ("copy_X","pixel_X","valid","pixel_all","valid_X")]
            for r in z["results"][m]["records"]] for m in z["models"]],float)
assert np.array_equal(x[:,:,:4],arrays["sample"])
assert np.isfinite(x).all() and x.shape==(7,24,5)
arrays["sample"]=x
buf=io.BytesIO()
np.savez_compressed(buf,**arrays)
with (TARGET/"paired.npz").open("xb") as f:f.write(buf.getvalue())
h=digest(buf.getvalue())
with (TARGET/"paired.json").open("x") as f:
    json.dump(dict(job=os.environ["SLURM_JOB_ID"],pins=pins,outcomes=h,
                   shapes={k:list(v.shape) for k,v in arrays.items()}),f,sort_keys=True)
print("all,conflicts",x[:,:,2].mean(),x[:,:,4].mean(),h)
