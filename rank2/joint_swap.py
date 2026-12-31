"""Pure numeric swaps, conditioned on pass count and grade. PPE development."""
from collections import defaultdict
from pathlib import Path
from fractions import Fraction as F
import zipfile,json,os,sys
import numpy as np
from rank2.joint import read,c,ppe,options

def edges_for(y,b,x,allow,groups):
    candidates=defaultdict(list)
    total=F(0)
    for i,(a,row,u,mask) in enumerate(zip(y,b,x,allow)):
        p,base,opts=options(a,row,u,mask)
        total+=base
        o=np.argsort(-u,kind='stable')
        for v,grid,rel,seen,cut in opts:
            if abs(cut)!=1 or seen:continue
            high=cut>0
            j=int(o[0 if high else -1])
            assert mask[j] and not rel and j not in row
            candidates[p,int(a[j]),high,v].append((i,j))
    out=[]
    for sign in (-1,1):
        pairs=[]
        for (p,g,h,v),opts in list(candidates.items()):
            if v!=sign:continue
            for i,j in opts:
                for r,s in candidates[p,g,not h,0]:
                    if i==r:continue
                    (a,u),(d,w)=((i,j),(r,s)) if h else ((r,s),(i,j))
                    if x[a,u]<=x[d].max() or x[d,w]>=x[a].min():continue
                    pairs.append((int(groups[a]!=groups[d]),float(x[a,u]-x[d,w]),a,u,d,w))
        out.append(pairs)
    return total,out

def choose(pairs,within=False):
    used=set();accepted=[]
    for mix,dist,i,j,r,s in sorted(pairs,key=lambda q:(q[1],q[2:])):
        if i in used or r in used or within and mix:continue
        used.update([i,r])
        accepted.append((i,j,r,s))
    return accepted

def run(task):
    y,b,X,allow=read(task)
    with zipfile.ZipFile(c.DATA/'data.zip') as z:
        raw=json.loads(z.read(f'data/{task}_best_of_k/{ppe.FIRST}.json'))
        groups=[q[1] for q in sorted(map(ppe.tag,raw))]
    res=[]
    for u in range(13):
        x=X[:,:,u]
        v,es=edges_for(y,b,x,allow,groups)
        q=[int(v)]+[len(choose(e,cond)) for cond in (False,True) for e in es]
        res.append(q)
        if task=='gpqa':print('gpqa',u,q)
    for k in (1,3):
        lo=max(t[0]-t[k] for t in res);hi=min(t[0]+t[k+1] for t in res)
        print('COMMON',task,k,lo,hi,hi-lo)
    return res
if __name__=='__main__':
    res={task:run(task) for task in sys.argv[1:] or c.TASKS}
    (Path(os.environ['RANK_PRIVATE'])/'swap_screen.json').write_text(json.dumps(res))
    print('PASS swap screen',list(res))
