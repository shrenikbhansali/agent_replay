"""322. Print training fit before the full experiment. No changes to sealed paths."""
import inspect_cycle as cycle,inspect_reader as base,inspect_audit as audit
import sys,numpy as np
audit.schedule=cycle.epochs
audit.sources=cycle.ingredients
base.sources=cycle.ingredients
for job in sys.argv[1:]:
    v=audit.scan(job)
    print('timing',job,v.m['wall'],v.m['peak'],v.seen.max(),len(np.flatnonzero(v.seen)),flush=True)
    for r in audit.describe(v):
        if r['t']==4 and r['sample']in ('held','touched'):
            print('profile',job,r['sample'],r['view'],r['point'],*[round(float(r[t]),4)for t in ('mean','target','top','brier')],flush=True)
