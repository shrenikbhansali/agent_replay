"""Longitudinal matrices. Request within service, then service, order and split."""
from cl_long import *
from cl_delta_report import save,grouped,endpoint,DEST
from cl_address import find,load
import argparse

def index(ds,s):
    return {x[0]:x for x in data(ds,s,'new','train')}
def teacher_quality(ix,log,parsed,picks,generated):
    req=parsed[2]
    matched=[];true=[];hit=[];change=[]
    for j,x in enumerate(req):
        row=log[x['i']]
        z=ix[row[2]]
        assert x['y']==row[1]==default(z)
        name=wording(z[2]['labels'][z[3]])
        matched.append(picks[j]==name)
        for k in range(3):
            r=generated[4*j+k]
            _,names,values,_=cat.inspect_prompt(r[0])
            val=values[names.index(name)]if name in names else x['y']
            hit.append(name in names)
            true.append(r[1]==val);change.append(val!=x['y'])
        assert generated[4*j+3][1]==x['y']
    return dict(recovered=np.mean(matched),correct=np.mean(true),applicable=np.mean(hit),changed=np.mean(change))
def history(ds,m,s,order,k,old,ix,parts,seen):
    p,=ROOT.glob(f'runs/long_{ds}_{m}_{s}_{order}_{k}_*/complete.json')
    log=load(p);path=p.parent
    parent=find(ds,m,s)
    assert log['parent_hash']==sha(parent/'complete.json')
    assert all(sha(path/'code'/q)==v for q,v in load(path/'hashes.json').items())
    assert sha(path/'curve.npy')==log['curve']
    ids=sequence(ds,s,order)
    assert ids==log['sequence']and log['order']==order and log['method']==k
    assert log['test']==load(parent/'complete.json')['test']
    assert len(ids)==len(log['stages'])and log['counts']['steps']==P*len(ids)
    previous=[];added=[];quality=[];time=0.;queries=0;tokens=0
    for i,(service,stage)in enumerate(zip(ids,log['stages'])):
        name='adapter'if i+1==len(ids)else f'adapter_{i}'
        assert stage['adapter']==sha(path/name/'adapter_model.safetensors')
        assert stage['adam_step']==P*(i+1)and stage['phase']==i and stage['service']==service
        form=k if k in ('blank','mixed','sparse')else 'other'
        if (service,form)not in parts:parts[service,form]=incoming(ds,s,service,form)
        arriving=parts[service,form]
        assert stage['raw']==fp(arriving)and stage['past']==fp(previous)and stage['prior']==fp(added)
        more=[]
        if k in SYN:
            parsed=parse_log(ds,s,service,arriving)
            panel=None
            if k in READ:
                q=path/f'reader_{i}.npz'
                tc=stage['teacher']
                assert sha(q)==tc['sha']
                with np.load(q)as z:panel=z['panel']
                assert np.isfinite(panel).all() and np.max(abs(panel.sum(-1)-1))<1e-10
                text=cat.prompts(parsed[0],parsed[1],'panel')
                assert tc['fp']==fp([(x,0,'','read','probe')for x in text])
                assert tc['rows']==len(text)==panel.shape[0]*panel.shape[1]
                queries+=len(text);tokens+=tc['tokens'];time+=tc['seconds']
                # Equal service and panel ordering across histories. This compares two model reads.
                group='common'if k in ('frozen','keepfrozen')or i==0 else 'moving'+k
                seen[group,service].append((order,i,k,panel,stage['picks'],tc['fp']))
            picks=select(ds,s,k,parsed,panel)
            assert picks==stage['picks']
            more,plain=synth(ds,s,service,k,arriving,parsed,picks)
            assert stage['generated']==fp(more) and stage['canonical']==fp(plain)
            if k!='repeat':
                quality.append(dict(phase=i+1,service=service,**teacher_quality(ix,arriving,parsed,picks,plain)))
        joint,batch=make_step(ds,s,order,i,k,old,previous,added,arriving,more)
        assert stage['train']['fp']==fp(joint)and stage['train']['tokens_per_batch']==batch
        previous+=arriving;added+=more
    cost=dict(job=path.name,train_s=log['train_s'],reload=log['reload'],total_s=log['total_s'],peak=log['peak_mib'],
              queries=queries,teacher_tokens=tokens,teacher_s=time,**log['counts'])
    return path,cost,quality

def matrices(ds,m,s,v,k,path,initial,common):
    labels=sequence(ds,s,v)
    new=index_test={z[0]:z[2]['group']for z in data(ds,s,'new','test')}
    states=range(len(labels)+1)
    matrix=[];scores=defaultdict(list)
    for c in COHORTS:
        z0,y0,uid=initial[c]
        ids=np.array([index_test[u]for u in uid])if c=='new'else np.full(len(y0),-1)
        for t in states:
            if t==0:z,y,u=z0,y0,uid
            else:z,y,u=endpoint(path,c,t*P)
            assert np.array_equal(y0,y)and np.array_equal(uid,u)
            r=indicators(z,y);keys=list(r)
            for j,g in enumerate(labels if c=='new'else[-1]):
                keep=ids==g
                assert keep.any()
                q=np.array([r[h][keep].mean()for h in keys])
                matrix.append(dict(cohort=c,position=j+1 if c=='new'else 0,service=g,time=t,count=int(keep.sum()),**dict(zip(keys,q))))
                scores[g].append(q)
    # Rows are services, columns checkpoints. Diagonal entry after stage j is the arrival evaluation.
    a=np.stack([scores[g]for g in labels]);b=np.stack(scores[-1])
    n=len(labels);i=np.arange(n)
    p=a[i,i];q=a[i,i+1];final=a[:,-1]
    future=np.stack([a[t:,t].mean(0)for t in range(1,n)])
    measure=dict(A_before=b[0],A_final=b[-1],A_transfer=b[-1]-b[0],
                 before=a[:,0].mean(0),pre=p.mean(0),acquired=q.mean(0),gain=(q-p).mean(0),
                 final=final.mean(0),total_gain=(final-a[:,0]).mean(0),worst=final.min(0),
                 later_only=final[:-1].mean(0),forgetting=(final-q)[:-1].mean(0),next_pre=p[1:].mean(0),
                 next_pre_gain=(p-a[:,0])[1:].mean(0),all_future=future.mean(0),
                 first_end=final[0],first_drop=(final-q)[0],first_pre=p[0],last_pre=p[-1],
                 last_end=final[-1],last_gain=q[-1]-p[-1])
    for j in range(n):measure['age'+str(j)]=final[-j-1]
    log=load(path/'complete.json')
    common.append((v,k,a[:,0],b[0],q[0],log['stages'][0]['train']['fp'],log['stages'][0]['adapter'],log['eval'][str(P)]['new']['sha']))
    rows=[dict(term=term,**dict(zip(keys,x)))for term,x in measure.items()]
    return matrix,rows,keys

def summarize(m='olmo1',sets=DSETS,seeds=SEEDS,arms=METHODS,orders=ORD,label=''):
    costs=[];quality=[];views=[];profile=[];readchecks=[];paired=[];initial_checks=[]
    for ds,s in product(sets,seeds):
        old=training(ds,s,'warm')
        ix=index(ds,s);parts={};seen=defaultdict(list)
        parent=find(ds,m,s)
        initial={c:endpoint(parent,c)for c in COHORTS}
        common=[]
        for order in orders:
            table={}
            for k in arms:
                f=dict(ds=ds,model=m,seed=s,order=order,method=k)
                path,cost,teacher=history(ds,m,s,order,k,old,ix,parts,seen)
                mat,pr,metrics=matrices(ds,m,s,order,k,path,initial,common)
                table[k]=pr
                costs.append(dict(**f,**cost))
                quality.extend(dict(**f,**t)for t in teacher)
                views.extend(dict(**f,**t)for t in mat)
                profile.extend(dict(**f,**t)for t in pr)
            for k,r in table.items():
                for other,ref in table.items():
                    if k==other:continue
                    for a,b in zip(r,ref):
                        assert a['term']==b['term']
                        paired.append(dict(ds=ds,model=m,seed=s,order=order,method=k,base=other,term=a['term'],**{h:a[h]-b[h]for h in metrics}))
            print('verified',ds,s,order,len(arms),flush=True)
        assert sequence(ds,s,'forward')==sequence(ds,s,'reverse')[::-1]
        for v,k,aa,bb,score,train,weights,logits in common:
            assert np.array_equal(aa if v==common[0][0]else aa[::-1],common[0][2])
            assert np.array_equal(bb,common[0][3])
            if k not in READ+('other','onlyA'):continue
            ref='keepfrozen' if k in READ else 'other'
            if ref not in arms:continue
            b,=[x for x in common if x[0]==v and x[1]==ref]
            initial_checks.append(dict(ds=ds,model=m,seed=s,order=v,method=k,reference=ref,
                  train_equal=int(train==b[5]),weights_equal=int(weights==b[6]),npz_equal=int(logits==b[7]),**dict(zip(metrics,score-b[4]))))
        for (kind,g),entries in seen.items():
            if kind!='common':continue
            order,i,k,p,picks,layout=entries[0]
            for v,j,a,r,names,layout2 in entries:
                assert layout==layout2
                readchecks.append(dict(ds=ds,seed=s,service=g,order1=order,pos1=i+1,method1=k,order2=v,pos2=j+1,method2=a,
                    maxprob=float(abs(p-r).max()),tv=float(abs(p-r).sum(-1).mean()/2),agreement=float(np.mean(np.array(picks)==np.array(names)))))
    output=DEST/('long_'+m+label)
    def means(name,raw,cols,keys):
        scores=list(grouped(raw,cols+['seed'],keys))
        avg=list(grouped(scores,cols,keys,True))
        save(output/(name+'_seed.csv'),scores);save(output/(name+'_means.csv'),avg)
        return avg
    for name,items in [('cost',costs),('matrix',views),('profile',profile),('paired',paired),('teachers',quality),('readchecks',readchecks),('initial_checks',initial_checks)]:
        if items:save(output/(name+'.csv'),items)
    cols=['ds','model','method']
    res=means('profile',profile,cols+['term'],metrics)
    if paired:means('diff',paired,cols+['base','term'],metrics)
    if quality:
        qkeys=['recovered','correct','applicable','changed']
        means('teachers',quality,cols+['phase'],qkeys)
        means('teacher_later',[z for z in quality if z['phase']>1],cols,qkeys)
    for ds in sets:
        print(ds,'D/F/R/J final, F gain, D/J forgetting, A J')
        for k in arms:
            t={a['term']:a for a in res if a['ds']==ds and a['method']==k}
            scores=[t['final'][h]for h in ['ordinary','F','R','all5']]+[t['gain']['F'],t['forgetting']['ordinary'],t['forgetting']['all5'],t['A_final']['all5']]
            print(k,*[round(100*x,1)for x in scores])
    print('completed',len(costs),'trajectories',len(views),'matrix rows')
if __name__=='__main__':
    import sys
    if 'trial'in sys.argv:summarize(seeds=[11],arms=['keepfrozen'],orders=['forward'],label='_trial')
    else:summarize()

