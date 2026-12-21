"""Reader/schema smoke test after the first 170 full sweep. No tuning or labels."""
from cl_interface_report import *
from cl_rebuild_report import evidence
if __name__=='__main__':
    m='olmo1';s=11;h=0
    data,d,cost,old=audit(m,s,h)
    picks,score3,sig,valid=compute(public(s,'test'),data,d,old['B_active'])
    stats,seat=evidence(data,d,public(s,'dev'))
    assert sig['hard1944'].shape==(256,1944)and score3.shape==(256,4)
    assert all(y.shape==(H,4)for y in stats.values())
    assert np.unique(picks['inv3']).tolist()==[0,1,2,3]
    print(cost,'checked',len(picks),len(sig),len(stats),flush=True)
