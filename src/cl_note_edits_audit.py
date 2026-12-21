"""Check tokenization and paired exposures. Compute the anonymous edit optimum separately."""
from cl_note_edits import *
from transformers import AutoTokenizer
from prefix_receipts import checks,optimum,direct_sum,COSTS
from cl_delta_report import save
from cl_delta import roll
from collections import defaultdict
import numpy as np

def audit():
    print('toy exhaustive',checks(),flush=True)
    bank={}
    for m in ['olmo7','olmo1']:
        tok=AutoTokenizer.from_pretrained(str(ROOT/'models'/m),trust_remote_code=False,local_files_only=True)
        for s in SEEDS:
            panel=token_plan(s,tok)
            if s in bank:assert bank[s]==panel
            bank[s]=panel
            print('certified',m,s,panel['inputs'],flush=True)
    summary=[];curve=[]
    for s,v in bank.items():
        notes=v['notes']
        exact=optimum(notes)
        counts=defaultdict(list)
        rng=roll('221 visits',s)
        for i in range(256):
            order=rng.sample(notes,len(notes))
            # Independent evaluations of empirical subset risk, averaged over all m.
            for m in range(1,B+1):
                for z,cc in zip(COSTS,direct_sum(order[:m])):counts[z].append(cc/m)
        for name in COSTS:
            a=sum(r[name]for r in exact.values())/B
            e=float(np.mean(counts[name]))
            assert abs(e-float(a))<.1
            summary.append(dict(seed=s,criterion=name,optimal=float(a),numerator=a.numerator,
                            denominator=a.denominator,reset=float(exact[B][name]),simulation=e,
                            length=np.mean(list(map(len,notes))),identified=np.mean(v['identify'])))
            for n,d in exact.items():curve.append(dict(seed=s,criterion=name,remaining=n,optimum=float(d[name])))
        print(s,summary[-4],flush=True)
    save(DIR/'anonymous.csv',summary)
    save(DIR/'counts.csv',curve)
    print('committed',record(READY,bank),flush=True)
if __name__=='__main__':audit()

