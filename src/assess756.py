"""Paired completion, switching and access costs. Reuse the same room draws throughout."""
import sqlite3,sys,os,collections,itertools,time
import finish755 as grade
from finish755 import test,design,rules,agent,hx,load,sha,put,sheet,write,Path,ROOT,MEASURES,STATES
import numpy as np
OUT=ROOT/'results/program/756'
DRAWS=10000
VARS=design.POLICIES
BANDS=('all','incoming','earlier','novel','known','incoming_novel','earlier_novel','freshword')
VIEWS=rules.POLICIES+('rate','oracle')
METRICS=tuple(MEASURES)+('visible','check_input','check_output','tokens','switch','displays')
def load_set(m,orders):
    raw=collections.defaultdict(dict);charges={};refs={};overlap=[]
    for s in orders:
        a=test.config(m,s,'12345');p=grade.dest(a);q=p/'checked.json';z=load(q)
        assert z['pins']==grade.pins(a)and z['model']==m and z['order']==s
        for k,v in z['files'].items():assert v==sha(p/(k+'.csv'))
        refs[s]=sha(q)
        for x in sheet(p/'costs.csv'):
            idx=x['variant'],x['state'],s,int(x['release'])
            assert x['order']==s and idx not in charges
            charges[idx]={f:int(y)for f,y in x.items()if f not in ('variant','order','state')}
        overlap.extend(sheet(p/'overlap.csv'))
        for x in sheet(p/'cases.csv'):
            idx=x['variant'],x['state'];ident=s,int(x['release']),x['case']
            assert x['order']==s and ident not in raw[idx]
            r={k:y if k.startswith('p_')or k.endswith('_path')or k in ('variant','state','family','order','case','goal','room')else int(y)for k,y in x.items()}
            raw[idx][ident]=r
    target=list(itertools.product(VARS,STATES))
    assert set(raw)==set(target)
    keys=sorted(raw[target[0]])
    assert len(keys)==len(orders)*1680 and all(sorted(t)==keys for t in raw.values())
    records={idx:[raw[idx][k]for k in keys]for idx in target}
    return records,charges,refs,overlap
def conditions(records,charges,orders):
    base=records[VARS[0],STATES[0]]
    for table in records.values():
        for x,y in zip(base,table,strict=True):
            assert all(x[k]==y[k]for k in ('case','order','release','room','goal','arrived','incoming','taught','stored','verbatim','neighbor','top','copy_path','copy_win'))
    ids=sorted({r['room']for r in base});room=np.array([ids.index(z['room'])for z in base])
    n=len(base);assert n==len(orders)*1680
    blocks={(s,i):np.flatnonzero([x['order']==s and x['release']==i for x in base])for s in orders for i in range(2,7)}
    assert all(len(g)==84*i for (s,i),g in blocks.items())
    arm={};choices={}
    for (v,w),rr in records.items():
        data={u:np.array([[x[u+'_'+q]for q in MEASURES]for x in rr],dtype=float)for u in ('D','R','copy')}
        assert np.all(data['copy'][:,MEASURES.index('calls')]==0)
        for mode in VIEWS:
            cost=np.zeros((n,2));pos=np.zeros(n);switch=np.zeros(n)
            if mode=='copy':a=data['copy']
            else:
                if mode=='oracle':
                    pos[:]=data['R'][:,0]>data['D'][:,0]
                else:
                    h='audit'if mode=='rate'else mode
                    pos[:]=[x['p_'+h]=='R'for x in rr]
                    if mode=='rate':
                        for g in blocks.values():pos[g]=pos[g].mean()
                    if w=='after'and mode!='rate':
                        switch[:]=pos!=np.array([x['p_'+h]=='R'for x in records[v,'before']])
                a=data['D']*(1-pos[:,None])+data['R']*pos[:,None]
            if mode in ('audit','skill','global','stale'):
                state='before'if mode=='stale'else w
                for (s,i),g in blocks.items():
                    check=charges[v,state,s,i]
                    assert check['n']==len(g)
                    cost[g]=np.array([check['check_in'],check['check_out']])/len(g)
            tokens=a[:,MEASURES.index('inputs')]+a[:,MEASURES.index('outputs')]
            arm[v,w,mode]=np.column_stack([a,tokens,cost,tokens+cost.sum(axis=1),switch,pos])
            choices[v,w,mode]=pos
    assert all(x.shape==(n,len(METRICS))for x in arm.values())
    assert all(np.array_equal(arm[v,'before','audit'],arm[v,'before','stale'])for v in VARS)
    assert all(np.array_equal(choices[v,'before','audit'],choices[v,'after','stale'])for v in VARS)
    return ids,room,blocks,arm,base
def groups(x):
    return dict(all=True,incoming=x['incoming'],earlier=1-x['incoming'],novel=1-x['taught'],known=x['taught'],
              incoming_novel=x['incoming']and not x['taught'],earlier_novel=not x['incoming']and not x['taught'],
              freshword=1-x['verbatim'])
def values(arm):
    result={}
    for v in VARS:
        def win(w,u):return arm[v,w,u][:,0]
        before,after=STATES
        for w in STATES:
            for u in VIEWS:result[v,w+'.'+u]=win(w,u)
            for u in VIEWS:
                if u!='audit':result[v,w+'.audit-'+u]=win(w,'audit')-win(w,u)
            result[v,w+'.read_gain']=win(w,'R')-win(w,'D')
        result[v,'substitution']=result[v,'before.read_gain']-result[v,'after.read_gain']
        for u in ('D','R','age','audit','copy','oracle'):
            result[v,'update.'+u]=win(after,u)-win(before,u)
        assert np.array_equal(result[v,'update.D']-result[v,'update.R'],result[v,'substitution'])
        for competitor in VARS:
            for w in STATES:
                for u in ('D','R'):
                    result[v,w+'.audit-'+competitor+'.'+u]=win(w,'audit')-arm[competitor,w,u][:,0]
    return result
def transition(arm,ids,mask,tag):
    rows=[];labels=['neither','D','R','both']
    for v in VARS:
        sides=[(arm[v,w,'D'][:,0]+2*arm[v,w,'R'][:,0]).astype(int)for w in STATES]
        for left in range(4):
            g=mask&(sides[0]==left);n=int(g.sum())
            for right in range(4):
                hit=int((g&(sides[1]==right)).sum())
                rows.append(dict(**ids,group=tag,variant=v,before=labels[left],after=labels[right],prior=n,count=hit,fraction=hit/n if n else''))
    return rows
def estimate(m,orders,records,charges):
    ids,room,blocks,arm,base=conditions(records,charges,orders)
    assert len(ids)>=2
    col=values(arm)
    data=np.column_stack(list(col.values()))
    weights=np.random.default_rng(11756).multinomial(len(ids),[1/len(ids)]*len(ids),DRAWS).astype(float)
    common=dict(model=m,orders=orders)
    per=[];means=[];effects=[];counts=[];runs=[];out={}
    G={lab:np.array([bool(groups(x)[lab])for x in base])for lab in BANDS}
    for lab,mask in G.items():
        if not mask.any():continue
        counts.extend(transition(arm,common,mask,lab))
        # Equal game weights within release, equal weights on releases then orders.
        # For sparse descriptive cuts retain nonempty releases only and disclose support.
        by={s:[]for s in orders}
        for (s,i),g in blocks.items():
            keep=g[mask[g]]
            if len(keep):by[s].append((i,keep))
        assert lab not in ('all','incoming','earlier')or all(len(x)==5 for x in by.values())
        by={k:x for k,x in by.items()if x}
        census=dict(**common,group=lab,records=int(mask.sum()),games=len({x['case']for j,x in enumerate(base)if mask[j]}),
             rooms=int(len(set(room[mask]))),blocks=sum(map(len,by.values())))
        coef=np.zeros(len(mask));theta=np.zeros((DRAWS,data.shape[1]))if lab in ('all','incoming','earlier')else None
        for s,parts in by.items():
            for i,g in parts:
                mass=1/len(by)/len(parts)
                coef[g]=mass/len(g)
                if theta is not None:
                    denom=weights@np.bincount(room[g],minlength=len(ids))
                    assert denom.min()>0
                    agg=np.zeros((len(ids),data.shape[1]))
                    np.add.at(agg,room[g],data[g])
                    theta+=(weights@agg)*(mass/denom[:,None])
                if lab in ('all','incoming','earlier'):
                    for (v,w,u),a in arm.items():
                        per.append(dict(model=m,order=s,release=i,group=lab,n=len(g),variant=v,state=w,policy=u,
                                **dict(zip(METRICS,a[g].mean(axis=0)))))
            keep=np.concatenate([g for i,g in parts]);c=coef[keep]/coef[keep].sum()
            d=c@data[keep]
            for (v,f),z in zip(col,d,strict=True):runs.append(dict(model=m,order=s,group=lab,variant=v,measure=f,value=z))
        assert abs(coef.sum()-1)<1e-8
        val=coef@data
        for (v,w,u),a in arm.items():means.append(dict(**census,variant=v,state=w,policy=u,**dict(zip(METRICS,coef@a))))
        out[lab]=census,val,theta
    for name in ('incoming','earlier'):assert out[name][2] is not None
    out['incoming-earlier']=dict(**common,group='incoming-earlier',records=int(len(room)),games=out['all'][0]['games'],rooms=len(ids),blocks=len(blocks)),out['incoming'][1]-out['earlier'][1],out['incoming'][2]-out['earlier'][2]
    for lab,(census,val,theta)in out.items():
        lo,hi=np.quantile(theta,[.025,.975],axis=0)if theta is not None else (['']*len(col),['']*len(col))
        for j,(v,f)in enumerate(col):
            effects.append(dict(**census,variant=v,measure=f,value=val[j],lo=lo[j],hi=hi[j]))
    return dict(stage=per,means=means,effects=effects,transitions=counts,byorder=runs)
def main(m,orders):
    assert m in ('olmo1','olmo7')and orders in ('1','2','3','12','123')
    records,fees,certs,overlap=load_set(m,orders)
    results=estimate(m,orders,records,fees)
    for x in results['effects']:
        if x['variant']=='VX'and x['group']in ('all','incoming','earlier','incoming-earlier')and x['measure']in ('before.audit-age','before.audit-R','substitution'):
            print(x['group'],x['measure'],x['value'],x['lo'],x['hi'])
    loc=OUT/m/orders;loc.mkdir(exist_ok=False,parents=True)
    files={k:write(loc/(k+'.csv'),items)for k,items in results.items()}
    print('verified',put(loc/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],origin=certs,files=files,code=sha(Path(__file__)),
          draws=DRAWS,original=len(overlap),identical=sum(int(z['same'])for z in overlap))))
if __name__=='__main__':
    os.umask(0o077);main(*sys.argv[1:])
