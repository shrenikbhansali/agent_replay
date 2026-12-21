"""Mock the device, assert score consistency and retrieval inequalities."""
import numpy as np
from device_policy import setup,rollout,source,ARMS,checks,compact
from mask_agent import profile
from score_cert import squash
from graph_engine import planner
def main():
    rng=np.random.default_rng(296)
    n=0
    for m in ['1','7']:
        for a in 'mh':
            dev,data,info,states=setup(m,a,'draw'if m=='1'else'uniform')
            occ={u:rng.normal(size=b.ids.shape)for u,b in dev.items()}
            assert all(p.exists()for p in source())
            def ask(keys,stage):return [occ[u][e]for u,e in keys]
            for name,(u,w)in states.items():
                base={};cost={}
                for arm in ARMS:
                    d,k,z,s0,meta=rollout(dev,u,w,info['cal'],arm,ask)
                    if arm=='dense':
                        base[0]=compact(d,dev)
                        base[1]={q:v for q0,v0 in zip(k,z)for q,v in zip(q0,v0)}
                    else:
                        ck=checks(dev,k,z,d,base)
                        assert ck['flips']==ck['mismatch']==ck['unmatched']==0,ck
                    cost[arm]=meta['queries']
                    n+=len(dev)
                print(m,a,name,cost,flush=True)
                assert cost['act']<=cost['teach']<=cost['struct']<=cost['dense']
    print('tested',n,flush=True)
if __name__=='__main__':main()

