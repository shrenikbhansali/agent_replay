"""Continual learning comparisons. Check inputs and paired predictions, not just published numbers."""
from cl_delta import *
from cl_delta_report import endpoint,save,grouped,DEST
from cl_address import find,load,softmax
from cl_bind import scores
import argparse
LOOP={
 'replay': [('warm',0),('other',2),('empty',2),('mixed',2),('confirm',2),('other',16),('empty',16)],
 'cross': [('warm',0),('other',16),('empty',16)],
 'retain':[('warm',0),('other',0),('other',2),('empty',2),('mixed',2),('other',16),('fresh',0),
           ('orth',0),('orth_rep',2),('ema',2),('ema_half',2),('half',2)],
 'bind':[('warm',0),('other',2),('mixed',2),('b_warm',0)]+[('b_'+m,r)for r in (0,2)for m in ('all','suffix','continue')],
}
ALT=['fresh','orth','orth_rep','ema','ema_half','half']
def collect(which,model,seeds,sets):
    dir_=DEST/(which+'_'+model)
    out=[];checks=[];pairs=[];cost=[];example=[]
    for ds in sets:
        for seed in seeds:
            base=find(ds,model,seed)
            parent=load(base/'complete.json')
            per={}
            keys={}
            for name,rep in LOOP[which]:
                prefix='bind'if name.startswith('b_')else 'retain'if name in ALT else 'delta'
                m=name.removeprefix('b_')
                tag=name+str(rep)
                path=find(ds,model,seed,m,rep,prefix=prefix)
                rec=load(path/'complete.json')
                assert rec['counts']['steps']==N and rec['seed']==seed and rec['dataset']==ds
                parentpath=path if m=='warm' else (ROOT/'runs'/rec['parent'])
                if m!='warm':
                    assert rec['parent_hash']==sha(parentpath/'complete.json')
                assert parentpath==base or (prefix=='bind'and parentpath==find(ds,model,seed,prefix='bind'))
                data=rec['train']
                if prefix=='delta':assert sha(path/'adapter/adapter_model.safetensors')==rec['adapter']
                if prefix=='retain':assert sha(path/'updated.safetensors')==rec['state_sha']
                if prefix=='bind':assert sha(path/('adapter/adapter_model.safetensors'if m=='warm'else'updated.safetensors'))==rec['adapter']
                if prefix=='delta'and m not in ('warm','other','mixed','empty','confirm'):raise ValueError(m)
                expect=m if prefix=='delta' or m=='warm'else 'other'
                assert data['fp']==fp(stream(ds,seed,expect,rep))
                meta=dict(ds=ds,model=model,seed=seed)
                cost.append(dict(**meta,arm=tag,run=path.name,parent=parentpath.name,gpu=rec['device'],train_s=rec['train_s'],
                                 total_s=rec['total_s'],train_tokens=rec['counts']['train'],padded=rec['counts']['train_padded'],
                                 replay_tokens_extra=rec.get('ema_extra_tokens',0),peak_mib=rec['peak_mib'],train_rows=rec['train']['rows']))
                for c in COHORTS:
                    assert rec['test'][c]['fp']==parent['test'][c]['fp']
                    lev=[N]+(['slow']if 'slow'in rec['eval']else[])
                    for i in lev:
                        z,y,ids=endpoint(path,c,i)
                        if c in keys:assert np.array_equal(keys[c][0],y)and np.array_equal(keys[c][1],ids)
                        else:keys[c]=y,ids
                        arr={tag+('_'+str(i)if i!=N else ''):z}
                        fields=rec['eval'][str(i)][c]
                        if prefix=='bind':
                            with np.load(path/f'probe_{i}_{c}.npz')as f:
                                h=f['z'];d=f['d'];val=f['values']
                                pred=scores(softmax(h),softmax(d),val)
                                assert np.allclose(pred['primary'],z)
                                arr[tag+'_hard']=pred['hard']
                                a=z.copy();a[:,4]=z[:,0];arr[tag+'_guard']=a
                                assert np.array_equal(h[:,1],h[:,2])and np.array_equal(d[:,1],d[:,2])
                                loc=(val[:,1]!=val[:,2]).argmax(-1)+1
                                l=h.argmax(-1)
                                checks.append(dict(**meta,arm=tag,cohort=c,max_z=fields.get('max_z',0),changes=fields.get('changed_z',0),
                                   right=float((l[:,2]==loc).mean()),miss=float((l[:,2]==0).mean()),
                                   false_read=float((l[:,3]>0).mean()),false_history=float((l[:,4]>0).mean())))
                        for n,pred in arr.items():
                            q=indicators(pred,y)
                            per[c,n]=q
                            out.append(dict(**meta,cohort=c,arm=n,**{k:float(v.mean())for k,v in q.items()}))
                            bad=np.flatnonzero(q['ordinary']&~q['edited'])
                            if len(bad):
                                b=bad[0];fmt=lambda a:''.join(ACTIONS[v]for v in a)
                                example.append(dict(**meta,cohort=c,arm=n,i=int(b),uid=ids[b],want=fmt(y[b]),got=fmt(pred[b].argmax(-1))))
            for (c,a),u in per.items():
                for (c2,b),v in per.items():
                    if a==b or c!=c2:continue
                    details=dict(**meta,cohort=c,arm=a,control=b)
                    for k in u:
                        diff=float(u[k].mean()-v[k].mean())
                        win=int((u[k]&~v[k]).sum());lose=int((~u[k]&v[k]).sum())
                        assert diff*1024==win-lose
                        details.update({k:diff,k+'_win':win,k+'_loss':lose})
                    pairs.append(details)
    cols=list(v)
    avg=list(grouped(out,['ds','model','cohort','arm'],cols))
    diff=list(grouped(pairs,['ds','model','cohort','arm','control'],cols,True))
    for name,rows in [('runs',out),('checks',checks),('costs',cost),('paired',pairs),('means',avg),('diff',diff),('examples',example)]:
        if rows:save(dir_/(name+'.csv'),rows)
    for ds in sets:
        print('dataset',ds,'old/new ordinary, edited, F, R, all5')
        for n in sorted({v['arm']for v in avg}):
            if n.endswith(('_guard','_hard')):continue
            r=[m for m in avg if m['ds']==ds and m['arm']==n]
            print('%20s'%n,*[' '.join('%5.1f'%(v[k]*100)for k in ('ordinary','edited','F','R','all5'))for v in r[::-1]])
    print('paired',len(pairs),'OK')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('which',choices=LOOP);p.add_argument('model',nargs='?',default='olmo1')
    a=p.parse_args();collect(a.which,a.model,SEEDS,DSETS)

