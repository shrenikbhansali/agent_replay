"""Paired contrasts for the document and request interventions. Development only."""
import numpy as np,sys
from api_report import accounts,evidence,save,probe,get,spec,paired,report,OUT,CASES
methods=CASES+[('pairpage','plain'),('pairbare','plain')]
comparisons=[('pair','mix'),('pairpage','page'),('pairbare','bare'),('mix','page'),('pair','pairpage'),
      ('pair','pairbare'),('pair','bare'),('pair','page'),('pair','base'),('pair','base_recall'),
      ('pair_recall','pair'),('base_recall','base')]
stats='nodoc alldoc first next known together apart uniform delta gain plus_one minus_one equal25 equal50'.split()
def assemble(rows):
    def one(r):
        out=r.copy()
        for p in [25,50]:out[f'equal{p}']=(1-p/100)*r['delta']+(p/100)*r['gain']
        return [out[k]for k in stats]
    return np.array([one(r)for r in rows])
def sensitivity(xs,groups):
    # Same target and same pairing after removing all appearances of each one name.
    tools=sorted(set(t for g in groups for t in g.split('|')))
    mat=np.array([[int(t not in g.split('|'))for g in groups]for t in tools])
    assert (mat.sum(1)>0).all()
    scores=(mat@xs)/mat.sum(1)[:,None]
    return scores.min(axis=0),scores.max(axis=0)
def run(split,models):
    assert split=='dev'
    ev=evidence(split)
    aggregate=[];contrasts=[];runs=[]
    for model in models:
        for guide in ('olmo7','olmo1','olmo13','lex'):
            acc=list(accounts(ev,guide,False))
            groups=[a[0]['group'] for a in acc]
            ys={};lesson={}
            for m,v in methods:
                code=m if v=='plain'else m+'_recall'
                saved=get(spec(model,m,v,split))
                vals=probe(saved,v,acc)
                arr=assemble(vals)
                s=saved['stats']
                tr=s['training']
                if tr:
                    assert tr['steps']==96
                    lesson[code]=tr['targets']
                ys[code]=arr
                for row in report(vals,guide=='olmo7'):
                    aggregate.append(dict(model=model,guide=guide,variant=code,**row))
                if guide=='olmo7':
                    runs.append(dict(model=model,variant=code,job=saved['d'],input=s['input'],output=s['output'],
                          truncated=s['truncated'],train=tr.get('tokens',0),targets=tr.get('targets',0),adapter=tr.get('adapter','')))
                    print(model,code,*np.round(arr.mean(0)[[0,1,4,5,6,8,9]],4),flush=True)
            assert len(set(lesson.values()))==1
            for a,b in comparisons:
                x=ys[a]-ys[b]
                mean=x.mean(0)
                coeff=paired(x,groups)
                low,high=sensitivity(x,groups)
                for k,n in enumerate(stats):
                    contrasts.append(dict(model=model,guide=guide,first=a,second=b,metric=n,n=len(groups),delta=mean[k],
                       lo=coeff[0,k],hi=coeff[1,k],omit_low=low[k],omit_high=high[k]))
    for name,rows in [('arms',aggregate),('differences',contrasts),('cost',runs)]:
        save(OUT/f'factor267_{split}_{name}.csv',rows)
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
