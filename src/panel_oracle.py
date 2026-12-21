"""Solve and certify the strongest linear mask comparator for 69 and 74."""
import numpy as np
import stats_io as io
import sys
from panel_report import verified
from panel_risk import from_record,TAGS
import profile_oracle as oracle
import migration as mig


def run(name):
    folder,tag,rows=verified(name)
    migration=name=='migration'
    units=[(1,1,1),mig.PRICE] if migration else [(1,1,1)]
    designs=[];summary=[]
    for prices in units:
        parts=[[r] for r in rows] if migration else [rows]
        for i,cases in enumerate(parts):
            tables=[from_record(r)[2] for r in cases]
            for mode in ['T','U','both']:
                # Counts are indexed by bits [X1,X2,Y] from most significant to least.
                charges=[prices[0],prices[2],prices[1]]
                s=oracle.solve(tables,oracle.scores(3,mode),charges)
                keys=TAGS if mode=='both' else TAGS[:2] if mode=='T' else TAGS[2:]
                W=sum(charges)-1
                info=dict(charge=W,mode=mode,group=i,dataset=cases[0].get('dataset','amazon'))
                summary.append(dict(**info,status=s['status'],upper=s['upper'],lower=s['lower'],
                                    pp=100*np.sqrt(s['upper']),pp_lb=100*np.sqrt(s['lower']),
                                    gap=s['gap'],relaxation=s['relaxation'],**dict(zip(keys,s['mse']))))
                print(info,s['status'],'rms pp',round(100*np.sqrt(s['upper']),6),'rel. width',s['gap'])
                for j,v in enumerate(s['panels']):
                    designs.append(dict(**info,panel=j,n=int(cases[j]['n']),spent=v['spent'],lower=v['lower'],
                                  **dict(zip(keys,v['mse'])),**{f'lambda_{k}':a for k,a in zip(keys,v['weights'])},
                                  **{f'subset_{k:03b}':int(x) for k,x in enumerate(v['design'],1)}))
    io.write(f'{folder}/oracle_{tag}.csv',summary)
    io.write(f'{folder}/design_{tag}.csv',designs)


if __name__=='__main__':run(sys.argv[1])
