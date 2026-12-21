"""Audit each scored record using shared binary and ordinal protocols."""
from stats_io import *
from qa_data import ORDERS
from qa_grade import CACHE,ordinal_stream,stream
import argparse
import rare_risk
import missed
import ordinal_risk


def run(which,order,ci):
    with np.load(CACHE) as data:allrows=dict(data)
    name=which+'_'+order+'_'+str(ci)
    out=[]
    if which=='binary':
        for idx,(k,y,_,_) in enumerate(stream(allrows)):
            if k['order']!=order or k['size']!=str(ci):continue
            primary=order=='native' and k['change']=='sft-to-dpo'
            print('binary',k)
            out.extend(rare_risk.benchmark(k,(y>0).astype(int),65536 if primary else 16384,3421031+239*idx))
    else:
        constants=[]
        for case in ordinal_stream(allrows,order,ci):
            print('ordinal',case.key,case.q,case.count)
            if which=='ordinal':
                primary=order=='native' and ci==0
                constants.append(dict(**case.describe(),**missed.certify(case.count,case.q)))
                out.extend(ordinal_risk.run(case,4096 if primary else 1024,1024 if primary else 512))
            elif which=='local':
                import local_real
                out.append(local_real.cohort(case))
            else:raise KeyError(which)
        if constants:write('qa/constants_'+order+'_'+str(ci)+'.csv',constants)
    write('qa/'+name+'.csv',out)
    print(name,len(out))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('which')
    p.add_argument('order')
    p.add_argument('ci',type=int)
    args=p.parse_args()
    (RES/'qa').mkdir(exist_ok=True)
    run(args.which,args.order,args.ci)
