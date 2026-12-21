"""Grade the complete placement cube, with paired cluster summaries and explicit cost."""
from seal470 import sources,sha,OUT,read,write,policy,SEEDS,WRITES,TYPES,load
from queryoracle import checks,lookup
from querystats import dump,csvfile
from pathlib import Path
from itertools import product,combinations
import numpy as np,os,sys
MEASURES='S C A valid prompt select promptC selection_losses first fires trigger changed inp out train_in train_out padded'.split()
AXES='WMH'
FULL=[''.join(t)for t in product(WRITES,repeat=3)]
def outcome(r,h,task,truth,cost):
    change,answer,prompt,selector,fallback=r['choices'][h]
    assert r['choices'][h]==policy(task,r['gen'],h)
    gen=r['gen'];reply=h if change else '2'
    def matches(g):
        z=g['den']
        return bool(truth and z and z[truth[0]]==truth[1])
    base=[gen[t]for t in '012'];branch=[base[0],base[1],gen[reply]]
    def score(group,a):return int(a!=-1 and matches(group[a]))
    def fp(group,a):return (None if a<0 else group[a]['den'][0])
    S=score(branch,answer);C=int(any(map(matches,branch)))
    assert C>=S and score(branch,prompt)<=C
    return dict(S=S,C=C,A=sum(map(matches,branch))/3.,valid=sum(bool(x['den']) for x in branch)/3.,
        prompt=score(branch,prompt),select=score(base,selector),promptC=int(any(map(matches,base))),
        selection_losses=C-S,first=int(matches(branch[0])),fires=int(bool(task['fired'][h])),trigger=int(change),
        changed=int(fp(branch,answer)!=fp(base,fallback)),inp=sum(v['inp']for v in branch),out=sum(v['out']for v in branch),
        train_in=cost['inp'],train_out=cost['out'],padded=cost['padded'])
def contrasts(X):
    # All lower-order contrasts are averaged over remaining factors.
    table={}
    for name in 'S C A valid prompt select trigger changed'.split():
        T=X[name]
        for ctrl in 'RN':
            tag=ctrl+'_'+name+'_'
            arms=[''.join(z)for z in product(ctrl+'F',repeat=3)]
            table[tag+'full']=T['FFF']-T[ctrl*3]
            for m in range(1,4):
                for sub in combinations(range(3),m):
                    key=''.join(AXES[j]for j in sub)
                    table[tag+key]=sum((-1)**sum(x[j]==ctrl for j in sub)*T[x]for x in arms)/(2**(3-m))
                    if m<3:
                        active=''.join('F'if j in sub else ctrl for j in range(3))
                        table[tag+key+'_alone']=T[active]-T[ctrl*3]
                        table[tag+'full_vs_'+key]=T['FFF']-T[active]
                    if m==2:
                        for level in (ctrl,'F'):
                            f=(set(range(3))-set(sub)).pop()
                            table[tag+key+'_'+AXES[f]+level]=sum((-1)**sum(x[j]==ctrl for j in sub)*T[x]for x in arms if x[f]==level)
    for tag in ['FFF','NNF','RRF','FFR']:
        for q in ['prompt','select']:
            table[tag+'_vs_'+q]=X['S'][tag]-X[q][tag]
        table[tag+'_prompt_gain']=X['prompt'][tag]-X['S'][tag[:2]+'N']
        table[tag+'_select_gain']=X['select'][tag]-X['S'][tag[:2]+'N']
    return table
def cells_array(cells):
    return {x:{tag:cells[x][:,j,:].mean(0) for j,tag in enumerate(FULL)}for x in MEASURES}
def summarize(cells,blocks,db,ids,stratum,d):
    n=len(ids)
    X=cells_array(cells)
    fx=contrasts(X)
    rows=[];applied=[];chosen=[];rescue=[];support=[]
    for k,which in enumerate(['outside','focused']):
        target=stratum==k
        # Choose fixed single or pair among other bundles on the same type of test.
        # Remove all observations for requests also tested in this bundle, including the opposite stratum.
        table={}
        for ctrl in 'RN':
            for size in (1,2):
                gates=[q for q in FULL if q.count('F')==size and q.count(ctrl)==3-size]
                assert len(gates)==3
                winner=np.zeros(n)
                for b in TYPES:
                    hold=(blocks==b)
                    training=target&~hold&~np.isin(ids,ids[hold])
                    assert training.any()
                    choice=max(gates,key=lambda a:X['S'][a][training].mean())
                    chosen.append(dict(type=which,bundle=b,control=ctrl,writes=size,choice=choice,n_train=int(training.sum())))
                    winner[hold]=X['S'][choice][hold]
                table[ctrl+'_S_full_vs_learned'+str(size)]=X['S']['FFF']-winner
            for metric in 'SC':
                def state(a):return cells[metric][:,FULL.index(a),:][:,target].ravel().astype(bool)
                base=state(ctrl*3);end=state('FFF')
                singles=[state(ctrl*j+'F'+ctrl*(2-j)) for j in range(3)]
                bad=~base
                help_rate=[x[bad].mean()for x in singles]
                loss_rate=[(~x[base]).mean()for x in singles]
                independent=1.-np.prod(1.-np.array(help_rate))
                harmed=1.-np.prod(1.-np.array(loss_rate))
                rescue.append(dict(type=which,control=ctrl,metric=metric,n=len(base),n_bad=int(bad.sum()),base=base.mean(),
                    rescue_W=help_rate[0],rescue_M=help_rate[1],rescue_H=help_rate[2],rescue_indep=independent,
                    rescue_union=np.any(singles,axis=0)[bad].mean(),rescue_full=end[bad].mean(),
                    harmed_indep=harmed,harmed_full=(~end[base]).mean(),
                    naive=(~base).mean()*independent+base.mean()*(1.-harmed),actual=end.mean()))
        score={**fx,**table}
        for clusters,tag in ((db,'database'),(blocks,'bundle')):
            dump(d,which+'_'+tag,clusters,target,score)
        for a in FULL:
            rows.append(dict(type=which,tag=a,n=int(target.sum()),**{x:X[x][a][target].mean()for x in MEASURES}))
        for j,b in enumerate(TYPES):
            ix=target&(blocks==b)
            for i,s in enumerate(SEEDS):
                for l,q in enumerate(FULL):
                    applied.append(dict(type=which,bundle=b,seed=s,tag=q,n=int(ix.sum()),**{
                        x:cells[x][i,l,ix].mean()for x in MEASURES}))
        for ctrl in 'RN':
            arms=[''.join(z)for z in product(ctrl+'F',repeat=3)]
            matrix=np.array([[1]+[np.prod([(1 if a[i]=='F'else -1)for i in sub]) for j in range(1,4)for sub in combinations(range(3),j)]for a in arms])
            assert np.linalg.matrix_rank(matrix)==8
            acted=np.stack([cells['trigger'][:,FULL.index(x),:]for x in arms],axis=-1)[:,target,:]
            changed=np.stack([cells['changed'][:,FULL.index(x),:]for x in arms],axis=-1)[:,target,:]
            support.append(dict(type=which,control=ctrl,design_rank=8,n=acted.shape[0]*acted.shape[1],
                n_active=int(acted.any(-1).sum()),n_change=int(changed.any(-1).sum()),
                bundles=int(len(set(blocks[target][acted.any((0,2))]))),databases=int(len(set(db[target][acted.any((0,2))])))))
    csvfile(d/'cells.csv',rows);csvfile(d/'bundle_draw.csv',applied);csvfile(d/'selected.csv',chosen)
    csvfile(d/'rescue.csv',rescue);csvfile(d/'support.csv',support)
    return fx
def grade():
    doc=load()
    p=OUT/'seal.json'
    sealed=read(p)
    assert sealed['sources']==sources()and len(sealed['rows'])==8640
    costs={}
    for r in sealed['models']:
        path=OUT.parents[2]/'runs'/r['run']/'complete.json'
        assert r['seal']==sha(path)
        for key,record in r['train'].items():
            k=int(r['run'].split('_')[1])
            costs[k,key]=record
    idx={(q['k'],q['b'],q['w'],q['m'],q['u']):q for q in sealed['rows']}
    assert len(idx)==len(sealed['rows'])
    truth,_=lookup('7',4)
    blocks=[];ids=[];db=[];focused=[]
    cells={x:np.zeros((2,27,480))for x in MEASURES}
    for b in TYPES:
        p0=doc['bundles'][b]
        for u in p0['ids']:
            i=len(ids);blocks.append(b);ids.append(u)
            task=p0['tasks'][u]
            db.append(task['db']);focused.append(int(task['focused']))
            for j,k in enumerate(SEEDS):
                for l,a in enumerate(FULL):
                    w,m,h=a
                    rec=idx[k,b,w,m,u]
                    metrics=outcome(rec,h,task,truth[u],costs[k,b+'_'+w])
                    for x in cells:cells[x][j,l,i]=metrics[x]
    d=OUT/'scores';d.mkdir(exist_ok=True)
    labels=dict(bundle=np.array(blocks),uid=np.array(ids),db=np.array(db),focused=np.array(focused),seed=np.array(SEEDS),arm=np.array(FULL))
    np.savez_compressed(d/'cube.npz',**labels,**cells)
    summarize(cells,labels['bundle'],labels['db'],labels['uid'],labels['focused'],d)
    print('done',write(d/'report.json',dict(seal=sha(p),grader=sha(Path(__file__)),oracle=checks('7',4),
          files={file.name:sha(file)for file in sorted(d.iterdir())if file.suffix in ('.npz','.csv')},missing=sum(truth[u]is None for u in ids))))
if __name__=='__main__':
    os.umask(0o077)
    grade()
