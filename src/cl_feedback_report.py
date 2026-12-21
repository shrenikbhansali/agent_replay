"""Exact action and feedback frontiers per fixed request, with matched initial acquisition."""
from cl_feedback import panel,check
from cl_alias_report import read
from cl_alias_eval import *
from cl_delta_report import grouped,save,DEST
from cl_signatures import classes
import argparse
def scores(s,item,picks,group_size):
    q={k:np.array([r[k]for r in item])for k in item[0]}
    x={}
    for name in ('inv3','one_at_a_time','corr3','inv9','fit81','vote81','hard3','prob3'):
        z=np.stack([p[name]for p in picks])
        ranks=np.argsort(-z,axis=-1,kind='stable')
        rank=np.argmax(ranks==q['col'][:,:,None],axis=-1)
        for budget in (0,1,2,3):
            hit=rank<=budget
            mistake=np.minimum(rank,budget)
            x[f'{name}_correct{budget}']=hit.astype(float)
            x[f'{name}_action{budget}']=(1+2*hit)/3
            x[f'{name}_rejected{budget}']=mistake
            x[f'{name}_asked{budget}']=np.minimum(rank+1,budget)
        assert np.all((rank==0)==(z.argmax(-1)==q['col']))
    for field in panel(1):
        x['ideal_'+field]=np.array([0]+[panel(i)[field]for i in range(1,5)])[group_size]
    for b in (0,1):
        x[f'advantage_key{b}']=x['inv3_correct0']-x[f'ideal_key{b}']
        x[f'advantage_action{b}']=x['inv3_action0']-x[f'ideal_action{b}']
    x['direct']=q['action'];x['ordinary']=q['ordinary']
    return x
def evaluate(m,s,k,expand=False):
    observations=[];picks=[];sig=[];extra=[]
    for h in HIST:
        o=read(m,s,h,k)[0]
        w=read(m,s,h,'warm')[0]
        col,y=expected(s,h,'B',k)
        z=o['B_active']
        hard=z.argmax(2)
        p=score(z)
        picks.append(p)
        sig.append(hard)
        t=TABLE.T[col]
        observations.append(dict(col=col,action=np.mean(hard==t,axis=1),
            ordinary=o['B_fallback'][:,0].argmax(1)==y,learned=(w['B_active'].argmax(2)==t).all(1),
            stale=(hard==y[:,None]).all(1),usual=y))
        if expand:
            from cl_interface_report import audit
            D,_,_,_=audit(m,s,h,k,'all',False)
            extra.append(np.hstack([D['test_'+str(j)].reshape(H,V,3).argmax(2)for j in range(24)]))
    signatures={'hard81':np.stack(sig)}
    if expand:
        signatures['hard1944']=np.stack(extra)
        signatures['union']=np.concatenate([signatures['hard81'],signatures['hard1944']],2)
    col=np.stack([t['col']for t in observations]);assert np.all(np.sort(col,0)==np.arange(4)[:,None])
    learnt=np.stack([t['learned']for t in observations]).all(0)
    usual=np.stack([t['usual']for t in observations])
    assert (usual==usual[0]).all()
    base=np.stack([t['stale']for t in observations]).all(0)
    out=[];rows=[]
    for name,words in signatures.items():
        groups=classes(words).sum(-1)
        stale=(words==usual[:,:,None]).all(2).all(0)
        x=scores(s,observations,picks,groups)
        for h in HIST:
            for j,t in enumerate(group(s,'B')):
                rows.append(dict(model=m,arm=k,seed=s,h=h,id=t['j'],interface=name,initial=int(learnt[j]),
                        constant=int(stale[j]),size=groups[h,j],picked=x['inv3_correct0'][h,j],
                        rank=x['inv3_rejected3'][h,j],ceiling=x['ideal_action0'][h,j]))
        masks=dict(all=np.ones(H,bool),initial=learnt,constant=stale,strict=learnt&stale,strict81=base&learnt)
        for subset,mask in masks.items():
            if not mask.any():continue
            fields={key:float(a[:,mask].mean())for key,a in x.items()}
            if subset in ('constant','strict'):
                assert np.isclose(fields['ideal_key0'],.25)and np.isclose(fields['ideal_action0'],16/27)
            out.append(dict(model=m,arm=k,seed=s,interface=name,subset=subset,count=int(mask.sum()),**fields))
            if subset in ('all','strict'):
                print(m,s,k,name,subset,int(mask.sum()),*[round(fields[q]*100,2)for q in ('ideal_key0','ideal_key1','inv3_correct0','ideal_action0','ideal_action1','inv3_action0')],flush=True)
    return out,rows
def main(m,arms,extra):
    check()
    dest=DEST/('feedback_'+m+('_expanded'if extra else ''))
    save(dest/'frontier.csv',[panel(m)for m in (1,2,3,4)])
    out=[];rows=[]
    for k,s in product(arms,SEEDS):
        a,b=evaluate(m,s,k,expand=extra)
        out.extend(a);rows.extend(b)
    keys=['model','arm','interface','subset']
    fields=[k for k in out[0]if k not in keys+['seed']]
    avg=list(grouped(out,keys,fields,True))
    pooled=[]
    for v in avg:
        sub=[r for r in out if all(v[k]==r[k]for k in keys)]
        n=sum(t['count']for t in sub)
        agg={k:v[k]for k in keys}
        agg.update(count=n,runs=len(sub))
        for key in fields:
            if key!='count':agg[key]=sum(float(t[key])*t['count']for t in sub)/n
        pooled.append(agg)
    for fn,r in [('means',avg),('pooled',pooled),('splits',out),('requests',rows)]:save(dest/(fn+'.csv'),r)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',nargs='?',default='olmo1')
    p.add_argument('--wide',action='store_true')
    a=p.parse_args();main(a.model,['other']if a.wide else ['warm','other'],a.wide)
