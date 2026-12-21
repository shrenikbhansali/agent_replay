"""What does holding the action grammar fixed and intervening on the displayed library do?"""
import sqlite3,sys,os,collections,itertools
import show683 as show
from show683 import ROOT,Path,hx,put,sha,load,lib,held
import trend564 as tr
from trend564 import np,sheet,write
OUT=ROOT/'results/program/684'
FIELDS=['p'+str(k)for k in range(1,7)]+['routine','joint','hidden_pick','target_present','inputs','outputs','full_diff','skill_diff']
def source(b,o):
    d=ROOT/'results/program/674'/('olmo'+b)/o/'fixed'
    origin=load(d/'checked.json')
    assert origin['files']['cases']==sha(d/'cases.csv')
    args=origin['args']
    a=show.config('olmo'+b,o,*(v+':'+args['fits'][v]for v in ('VA','VM','VP')))
    msgs,seq,bank,routes,idn=show.access(a);names,menus,_=show.conditions(o)
    assert names==seq
    regular={(x['variant'],x['case']):x for x in sheet(d/'cases.csv')if x['stage']=='6'and x['status']!='repeat'and x['tag']=='plain'and x['variant']in a.fits}
    assert len(regular)==504*3
    _,desc=lib.audit.enrolled()
    names=[lib.label(dict(code=k,obj='mug',place='table'))[0]for k in seq]
    assert len(set(names))==6
    roles={x['case']:i+1 for i in range(6)for x in held.public(o,i)[32:]}
    records=[];matches=[]
    for v,alltext in msgs.items():
        for k,q in routes.items():
            truth=lib.audit.triple(desc[k]);g=roles[k];u=regular[v,k]
            assert names[g-1]==truth[0]==u['role']and u['goal']==hx(truth)
            start=alltext[q['v6']]['text'];p0=lib.decode(start,bank)
            fst=lib.decode(u['call'],bank)
            if start!=u['call']:
                matches.append(dict(model=b,order=o,variant=v,case=k,old=u['call'],new=start,
                                    shifted=int(p0['code']!=fst['code']),win=u['win']))
            for shown,code in q.items():
                m=alltext[code];text=m['text']
                p=lib.decode(text,bank);guess=seq.index(p['code'])+1
                observed=tuple(lib.label(p))
                assert names[guess-1]==observed[0]
                rec=dict(model=b,order=o,variant=v,case=k,room=u['room'],skill=g,
                         view=shown,choice=guess,visible=len(menus[shown]),**{'p'+str(j):int(guess==j)for j in range(1,7)},
                         routine=int(g==guess),joint=int(observed==tuple(truth)),hidden_pick=int(p['code']not in menus[shown]),
                         target_present=int(seq[g-1]in menus[shown]),inputs=m['inputs'],outputs=m['outputs'],
                         full_diff=int(text!=start),skill_diff=int(guess!=seq.index(p0['code'])+1))
                records.append(rec)
    assert len(records)==504*3*15
    return records,matches,dict(grade=idn,prior=sha(d/'checked.json'),sequence=seq,roles=names)
def contrast(rows,arm,contrast_name):
    # Average matched wrong omissions for all eligible comparisons before taking a difference.
    v,views=arm
    parts=[np.mean([rows[v,view][f]for view in views],axis=0)for f in FIELDS]
    return np.asarray(parts)
def analyze(b):
    data=[];changes=[];metadata={};counts=[];effects=[];recheck=[]
    for o in '123':
        records,match,metadata[o]=source(b,o);data.extend(records);changes.extend(match)
        print(o,metadata[o]['roles'],len(match),flush=True)
        for v in ('VA','VM','VP'):
            different=[r for r in match if r['variant']==v]
            recheck.append(dict(model=b,order=o,variant=v,n=504,changes=len(different),skill=sum(x['shifted']for x in different)))
    cases=collections.defaultdict(dict)
    for r in data:
        key=(r['order'],r['case'])
        cases[key][r['variant'],r['view']]=r
    assert len(cases)==1512 and all(len(x)==45 for x in cases.values())
    defs={'early':[1,2,3,4],'all':list(range(1,7)),**{'target'+str(k):[k]for k in range(1,7)}}
    tapes=sorted({x['view']for x in data})
    for group,ok in defs.items():
        keys=[k for k in sorted(cases)if cases[k]['VA','v6']['skill']in ok]
        n=len(keys);assert n==len(ok)*252
        orders=np.array([k[0]for k in keys])
        rooms=[cases[k]['VA','v6']['room']for k in keys]
        base=dict(model=b,group=group,decisions=n,unique=len(set(k[1]for k in keys)),rooms=len(set(rooms)))
        arrays={};diffs={}
        for v in ('VA','VM','VP'):
            for view in tapes+(['other']if group=='early'else []):
                def score(k):
                    rows=cases[k];true=rows[v,'v6']['skill']
                    if view!='other':return [rows[v,view][f]for f in FIELDS]
                    vs=['omit'+str(i)for i in range(1,5)if i!=true]
                    assert len(vs)==3 and all(rows[v,t]['target_present']for t in vs+['v5'])
                    return contrast(rows,(v,vs),'other')
                values=np.asarray([score(k)for k in keys],dtype=float)
                assert values.shape==(n,len(FIELDS))
                arrays[v,view]=values
                for o in ['123','1','2','3']:
                    take=values if o=='123'else values[orders==o]
                    counts.append(dict(**base,variant=v,view=view,order=o,n=len(take),**dict(zip(FIELDS,take.mean(0)))))
        if group in ('early','all'):
            pairs=[('reverse','v6'),('first','v6'),('last','v6')]
            if group=='early':pairs=[('v5','v6'),('v5','other')]+pairs
            for l,r in pairs:
                d={v:arrays[v,l]-arrays[v,r]for v in ('VA','VM','VP')}
                for arm,score in {**d,'VA-VM':d['VA']-d['VM'],'VA-VP':d['VA']-d['VP']}.items():
                    for i,f in enumerate(FIELDS):
                        diffs[arm,l,r,f]=score[:,i]
            w,loo=tr.plan(rooms,10684)
            stats=np.stack(list(diffs.values()),axis=1)
            lo,hi=np.quantile(w@stats,[.025,.975],axis=0)
            jack=loo@stats
            for i,((v,l,r,f),x)in enumerate(diffs.items()):
                effects.append(dict(**base,arm=v,left=l,right=r,metric=f,delta=x.mean(),lo=lo[i],hi=hi[i],drop_min=jack[:,i].min(),
                      drop_max=jack[:,i].max(),**{'order'+o:x[orders==o].mean()for o in '123'}))
    return dict(cases=data,views=counts,effects=effects,checks=recheck,**({'changes':changes}if changes else {})),metadata
def main(b):
    assert b in ('1','7')
    results,metadata=analyze(b)
    d=OUT/b;d.mkdir(parents=True,exist_ok=False)
    files={name:write(d/(name+'.csv'),items)for name,items in results.items()}
    print('verified',put(d/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],sources=metadata,files=files,resamples=tr.K,
                         code={p.name:sha(p)for p in map(Path,[__file__,tr.__file__])})))
if __name__=='__main__':
    os.umask(0o077);main(*sys.argv[1:])
