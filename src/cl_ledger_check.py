from cl_usage import *
import time
s=ROOT/'results/cl/allocations.csv'
t=time.time();b,live=snapshot(incremental=True);print('incremental seconds',time.time()-t,flush=True)
with open(s)as f:prev={r['JobIDRaw']:r for r in csv.DictReader(f)}
t=time.time();b1,live1=snapshot()
with open(s)as f:last={r['JobIDRaw']:r for r in csv.DictReader(f)}
assert all(last[k]['gpu_sec']==v['gpu_sec']for k,v in prev.items()if v['State']in ('COMPLETED','FAILED'))
print('full seconds',time.time()-t,'counts',len(prev),len(last),'reserved',b,b1,'active',len(live),len(live1))
