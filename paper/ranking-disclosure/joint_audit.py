"""Audit a new binary table with an exact pass rate and optional coverage.

python3 -B joint_audit.py example.json --write proof.json
python3 -B joint_audit.py example.json --check proof.json

The JSON uses string fractions for exact f1 and coverage. In exact scope,
percentages denote closed intervals of half a last-place unit. In bounds
scope, use explicit closed [lower,upper] intervals in probability units.
The endpoints concern arbitrary row counts. Replication may be required.
"""
import argparse,json,sys
from fractions import Fraction as Q
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from rank2 import shape
from rank2.table_audit import Table,load,probability,require

def audit(report,proof=None):
    require(isinstance(report,dict) and not set(report)-{'t','f1','coverage','models','scope','targets'},'bad input fields')
    table=Table({k:v for k,v in report.items() if k!='coverage'})
    require(table.f1 is not None and len(table.spans)>=2,'supply exact f1 and at least two judges')
    cap=Q(1)
    if 'coverage' in report:
        c=probability(report['coverage'],'coverage')
        require(c<=table.t*table.f1<=table.t*c,'coverage incompatible with mean')
        # If C=0 then F1=0, and nonnegative profiles already vanish.
        cap=c or Q(1)
    if proof is not None: require(set(proof)==set(table.spans),'mismatched proof roster')
    saved={}
    intervals={}
    for model,row in table.spans.items():
        require(all(a<=cap for a,b in row.values()),'a printed lower endpoint exceeds coverage')
        normalized={k:(a/cap,min(b/cap,Q(1))) for k,(a,b) in row.items()}
        witness=(shape.intervals(table.t,normalized,None,targets=table.targets)
                 if proof is None else proof[model])
        bounds=shape.verify(table.t,normalized,None,witness)
        require(sorted(bounds)==table.targets,'incompatible report or missing endpoints')
        saved[model]=witness
        intervals[model]={k:(a*cap,b*cap) for k,(a,b) in bounds.items()}
    out={}
    for k in table.targets:
        lead={i:spans[k][0]-max(v[k][1] for j,v in intervals.items() if j!=i)
              for i,spans in intervals.items()}
        best=max(lead,key=lead.get)
        status='strict' if lead[best]>0 else ('reversible' if lead[best]<0 else 'boundary')
        out[str(k)]={'status':status,'winner':best if status=='strict' else None,
                     'minimum_lead_pp':{i:str(100*q) for i,q in lead.items()},
                     'bounds_pp':{i:[str(100*q) for q in d[k]] for i,d in intervals.items()}}
    return out,saved

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('report',type=Path)
    group=ap.add_mutually_exclusive_group()
    group.add_argument('--check',type=Path)
    group.add_argument('--write',type=Path)
    args=ap.parse_args()
    result,cert=audit(load(args.report),load(args.check) if args.check else None)
    if args.write:
        with args.write.open('x') as f:json.dump(cert,f,sort_keys=True)
    print(json.dumps(result,indent=2))
