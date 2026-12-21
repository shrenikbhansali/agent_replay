"""Full severe-bit tables for released systems and WMT25 repeat-report diagnostics."""
from stats_io import *
from wmt25_data import NAMES,PAIRS,GOLD
import itertools
import pandas as pd
import wmt_data as wd


def describe(x,y):
    assert x.dtype==bool and y.dtype==bool
    counts=np.bincount(x*2+y,minlength=4)
    return dict(n=len(x),**dict(zip(('n00','n01','n10','n11'),counts)),regression=counts[1]/len(x),
         improvement=counts[2]/len(x),net=y.mean()-x.mean(),change=np.mean(x!=y),
         old=x.mean(),new=y.mean(),smaller=np.mean(x!=y)>2*abs(y.mean()-x.mean()))


def all_pairs():
    table=[]
    for split in wd.SPLITS:
        rec=wd.load_inputs(split)
        labels=wd.labels(split)
        y=labels['y'][:,0]==1
        names=sorted(set(v['system'] for v in rec))
        assert not any(v.lower().startswith('ref') for v in names)
        for a,b in itertools.combinations(names,2):
            common=bool(set(r['uid'] for r in rec if r['system']==a)&set(r['uid'] for r in rec if r['system']==b))
            if not common:continue
            i,j,drop=wd.pair_idx(rec,a,b)
            if not len(i):continue
            table.append(dict(split=split,panel=0,old_system=a,new_system=b,source_mismatch=drop,
                    same_rater=np.mean(labels['rater'][i]==labels['rater'][j]),
                    same_text=np.mean([rec[u]['target']==rec[v]['target'] for u,v in zip(i,j)]),**describe(y[i],y[j])))
    with np.load(GOLD) as file:
        t=file['table']
        systems=file['vocab']
        for lang in np.unique(file['langs']):
            sub=t[file['langs']==lang]
            present=np.where(np.any(sub[:,:,0]>=0,axis=0))[0]
            names=[j for j in present if not systems[j].lower().startswith('ref')]
            for i,j in itertools.combinations(names,2):
                for k in (0,1):
                    x,y=sub[:,[i,j],k].T
                    ok=(x>=0)&(y>=0)
                    if ok.any():
                        table.append(dict(split='25'+lang,panel=k,old_system=systems[i],new_system=systems[j],source_mismatch=0,
                                   **describe(x[ok]==2,y[ok]==2)))
    write('translation_all_pairs.csv',table)
    data=pd.DataFrame(table)
    rows=[]
    for (split,panel),block in data.groupby(['split','panel']):
        # Undirected summary. Both orientations have equal weight.
        x=block.regression;y=block.improvement
        z=np.concatenate([x,y])
        d=abs(block.net)
        rev=(x>d).mean()/2+(y>d).mean()/2
        rows.append(dict(split=split,panel=panel,pairs=len(x),n_min=block.n.min(),n_median=block.n.median(),
             n_max=block.n.max(),median_gross=np.median(z),reg_p10=np.quantile(z,.1),reg_p90=np.quantile(z,.9),
             median_abs_net=d.median(),median_churn=block.change.median(),reg_gt_abs_net=rev,
             reg5_gt_net=.5*(np.mean((x>.05)&(x>d))+np.mean((y>.05)&(y>d)))))
    write('translation_pair_shifts.csv',rows)
    print('all pair records',len(data))
    print(pd.DataFrame(rows).head(5).round(4).to_string(index=False))


def panels():
    with np.load(GOLD) as f:t=dict(f)
    y=t['y'];n=len(y)
    assert t['same_rater'].shape==(n,6,6)
    assert np.array_equal(y,t['table'][:,[list(t['vocab']).index(k) for k in NAMES]])
    rows=[];cross=[];selfs=[];joint=[]
    for i,name in enumerate(NAMES):
        same=t['same_rater'][:,2*i,2*i+1]
        for label,ok in [('all',np.ones(n,bool)),('same',same),('different',~same)]:
            if not ok.any():continue
            selfrow=dict(system=name,raters=label,**describe(y[ok,i,0]==2,y[ok,i,1]==2))
            selfs.append(selfrow)
    masks={'all':np.ones(n,bool)}|{s:t['langs']==s for s in np.unique(t['langs'])}
    variants={'as_marked':y,'as_major':np.where(t['unknown'],2,y),'ignored':np.where(t['only'],0,y),
              'drop':y}
    for a,b in PAIRS:
        change=NAMES[a]+'-to-'+NAMES[b]
        eq=t['same_text'][:,a,b]
        rat=t['same_rater']
        diff=(~rat[:,2*a,2*a+1])&(~rat[:,2*b,2*b+1])
        for variant,labels in variants.items():
            clean=~t['unknown'][:,[a,b]].any((1,2)) if variant=='drop' else np.ones(n,bool)
            cases=masks|{'both_different_raters':diff,'same_rater_either':~diff,'identical_output':eq,'distinct_output':~eq}
            for language,selection in cases.items():
                mask=clean&selection
                if not mask.any():continue
                u,v=labels[mask,a]==2,labels[mask,b]==2
                lost=(~u)&v;won=u&~v
                first,second=lost.T
                kept=(first&second).sum()
                key=dict(change=change,variant=variant,split=language)
                cross.append(dict(**key,n=mask.sum(),r0=first.mean(),r1=second.mean(),first=int(first.sum()),second=int(second.sum()),
                     both=kept,both_rate=kept/mask.sum(),rep=kept/max(first.sum(),1),rep_back=kept/max(second.sum(),1),
                     jaccard=kept/max(1,(first|second).sum()),opposite=(first&won[:,1]).sum(),
                     pi0=won[:,0].mean(),pi1=won[:,1].mean(),both_raters_changed=diff[mask].mean(),
                     same_text=eq[mask].mean(),outside_training=np.mean(~t['prior'][mask])))
                for i,j in itertools.product(range(2),repeat=2):
                    rows.append(dict(**key,old_panel=i,new_panel=j,same_rater=rat[mask,2*a+i,2*b+j].mean(),**describe(u[:,i],v[:,j])))
            if variant!='as_marked':continue
            for i in (0,1,2):
                p=labels[:,[a,b],i] if i<2 else (labels[:,[a,b]]==2).sum(2)
                q=np.bincount(p[:,0]*3+p[:,1],minlength=9)
                joint.append(dict(change=change,panel=i,n=n,**{f't{j//3}{j%3}':v for j,v in enumerate(q)}))
    write('wmt25_panels.csv',rows)
    write('wmt25_replication.csv',cross)
    write('wmt25_self.csv',selfs)
    write('wmt25_full.csv',joint)
    v=pd.DataFrame(cross)
    print(v[v.split=='all'][['change','variant','n','first','second','both','r0','r1','rep','opposite','pi0','pi1','same_text']].round(5).to_string(index=False))
    print(pd.DataFrame(selfs).round(6).to_string(index=False))


if __name__=='__main__':panels();all_pairs()
