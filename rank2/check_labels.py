"""Pre-outcome consistency checks on the three source grade vectors."""
from pathlib import Path
import json, os
from rank2.cohort import quant_rows,rb_rows,ace_rows,SETTINGS,FOLDS,split

def conflicts(rows,task):
    ans={}
    for part in FOLDS:
        ids=split(task,part)
        x=0;rep=0;mix=0
        for i in ids:
            y,t=rows[i]
            d={}
            for k,v in zip(t,y,strict=True):d.setdefault(k,set()).add(int(v))
            x+=int(any(len(r)>1 for r in d.values()))
            rep+=int(len(d)<len(t))
            mix+=int(len(set(y))>1)
        ans[part]=dict(n=len(ids),mixed=mix,repeats=rep,conflicting=x)
        print(task,part,ans[part])
    return ans
def main():
    info={}
    for task in SETTINGS:
        rows={r['idx']:(r['score'],r['code']) for r in ace_rows(task,['idx','score','code'])}
        info[task]=conflicts(rows,task)
    rows={q:(y,t) for q,_,_,y,t in quant_rows()}
    for task in ('gsm','math_extra'):info[task]=conflicts(rows,task)
    info['rb']=conflicts({i:([1,0,0,0],x['chosen']+x['rejected']) for i,x in enumerate(rb_rows())},'rb')
    (Path(os.environ['RANK_PRIVATE'])/'labels.json').write_text(json.dumps(info,indent=2)+'\n')
if __name__=='__main__':main()
