"""322. Paired outcome changes with more practice on replayed search traces."""
from inspect_summary import references,reader,HOME,sha,read,lists,boot,OUT,table
import numpy as np
def run():
    ref,obs,order=references()
    match=read(HOME/'families309.json');assert match['streams']==sha(lists())
    mask=np.array([match['pool'][u]=='A'for u,_,_ in ref])
    groups=[k for u,k,f in ref]
    out=[]
    configs={'1':[(7802118,7802119),(7802456,7802457)],'7':[(7802120,7802121),(7802956,7803542)]}
    for size,cells in configs.items():
        grids=[]
        for pair in cells:
            levels={}
            for job in pair:
                args,ps,pc,keys=reader(str(job),ref,obs,order)
                assert str(args['size'])==size
                levels[args['pool']]=ps
            grids.append({k:{x:np.where(mask,levels['B'][k][x],levels['A'][k][x])for x in levels['A'][k]}for k in levels['A']})
        for limit in ('two','four','stop'):
            for metric in ('success','reward','actions','probes'):
                contrasts={}
                for key,setting in grids[0]:
                    if setting!=limit:continue
                    x,y=[g[key,limit][metric]for g in grids]
                    contrasts[key]=y-x
                for key in ['arrival','latest','transfer','stack']:
                    if key in contrasts and 'neural'in contrasts:contrasts[key+'_less_neural']=contrasts[key]-contrasts['neural']
                rows=boot(contrasts,groups)
                for r in rows:
                    out.append(dict(size=size,limit=limit,metric=metric,**r))
                    if limit=='four'and metric=='success'and r['contrast']in ('transfer','stack','neural','arrival','latest','transfer_less_neural'):
                        print(size,r['contrast'],*[round(100*r[c],3)for c in ('mean','low','high')],flush=True)
    p=OUT/'cycles322_changes.csv'
    assert not p.exists()
    table(p,out)
if __name__=='__main__':run()
