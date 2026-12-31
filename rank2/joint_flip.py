"""Second world. Keep early budgets and increase the original leader's gap."""
import numpy as np
import json,os
from pathlib import Path
from rank2.joint_lock import read,setup,CASES,model,solve

def run():
    y,b,X,allow=read('gpqa')
    path=Path(os.environ['RANK_PRIVATE'])/'flip.json'
    inputs={a:setup(y,b,allow,X[:,:,a]) for a in [1,12]}
    result={}
    for k in ('small','first12','first16','dyadic','first20'):
        for a,data in inputs.items():
            target=4 if a==1 else -4
            cap=solve(data,CASES[k],256,np.sign(target))
            if cap<abs(target)-1.e-5:continue
            item=model(data,CASES[k],target,70)
            result[f'{k}_{a}_{target}']=item
            print(k,a,target,cap,item['status'],item.get('count'),item.get('objective_bound'))
            path.write_text(json.dumps(result))
    print('PASS joint_flip')
if __name__=='__main__':run()
