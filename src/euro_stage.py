"""Local time stamps and prospective checks. No model runs here."""
import sys
from fractions import Fraction as F
from euro_reader import *
import stats_io as io

def training():
    design()
    spec=load(PREP)
    assert spec['plan']==digest(PLAN) and spec['source']==SIG
    assert spec['code']==codes(spec['code'])
    labels=restore(BASE/'labels.npz',spec['labels'])
    assert np.array_equal(labels['y'],np.arange(TEST+TRAIN)%2)
    assert np.array_equal(labels['source'][::2],labels['source'][1::2])
    assert len(np.unique(labels['source']))==(TEST+TRAIN)//2
    records=[];state={}
    for sid,(m,seed) in enumerate(STREAMS):
        root=trained(sid)
        c=load(root/'complete.json')
        assert c['signature']==digest(PREP) and c['hashes']==digest(root/'hashes.json')
        assert all(c[k]==v for k,v in ident(sid).items())
        h=load(root/'hashes.json')
        assert h[PLAN.name]==digest(PLAN) and h[PREP.name]==digest(PREP)
        assert all(v==digest(ROOT/'src'/k)for k,v in h.items()if k.endswith('.py'))
        assert gpu(sid) in c['device'].lower()
        x=restore(root/'steps.npz',c['summary'])
        np.testing.assert_array_equal(x['batches'].ravel(),indices(seed))
        assert x['values'].shape==(512,2) and np.isfinite(x['values']).all()
        assert set(c['adapters'])==set(SNAPS) and len(set(c['adapters'].values()))==3
        assert all(digest(root/k/'adapter/adapter_model.safetensors')==v for k,v in c['adapters'].items())
        tr=data(sid,'train')
        assert np.array_equal(tr['key'],labels['y'][TEST:])
        assert np.array_equal(tr['id'],labels['source'][TEST:])
        assert int(tr['length'].sum())==c['counts']['train'] and c['counts']['steps']==512
        trkeys={tr['x'][i,:l].tobytes()for i,l in enumerate(tr['length'])}
        assert len(trkeys)==TRAIN
        for b in range(4):
            q=data(sid,b)
            assert np.array_equal(q['key'],labels['y'][b*N:(b+1)*N])
            assert np.array_equal(q['id'],labels['source'][b*N:(b+1)*N])
            assert not any(q['x'][i,:l].tobytes()in trkeys for i,l in enumerate(q['length']))
        records.append(dict(**ident(sid),root=root.name,start=float(x['values'][:32,0].mean()),
                end=float(x['values'][-32:,0].mean()),seconds=c['seconds'],setup=c['setup'],peak=c['peak'],
                readout=c['readout'],**c['counts']))
        state[sid]=dict(folder=root.name,receipt=digest(root/'complete.json'),adapters=c['adapters'])
    return records,state


def launch():
    records,state=training()
    REPORT.mkdir(exist_ok=True)
    io.write('euro/fit.csv',records)
    print('launch',stamp(LAUNCH,dict(prep=digest(PREP),trained=state,plan=digest(PLAN),code=codes(FILES),
            duplicate=digest(ROOT/'notes/115_duplicate.md'),fit=digest(REPORT/'fit.csv'))))


def intervals(rec):
    import stopped_ci as ci
    params=rec['info']
    sample=ci.Study(params['p'],params['H'],params['c'],params['C'],tuple(rec['counts']))
    assert sample.L==params['L'] and sample.h==params['h']and sample.j==rec['j']
    assert F(*rec['q'])==F(*sample.score)
    inv=ci.Inversion(sample)
    return dict(study=inv.intervals(F(1,480)),marginal=[inv.intervals(sides=(s,))[0]for s in (0,1)])


def purchases(sid,band,setup,d):
    root,log,profile,flips,timing=unpack(sid,band,'paid',setup,d)
    assert [a['arm']for a in log]==sorted(a['arm']for a in log)
    draws=np.zeros((4,3,N),bool)
    grades=np.zeros_like(draws)
    for event in log:
        k=event['arm']
        for s,(x,y) in event['signals'].items():
            assert not draws[k,s,x].any()
            draws[k,s,x]=True;grades[k,s,x]=y
    totals=[];cirange=None
    for arm in range(4):
        given=load(root/f'estimate_{arm}.json')
        assert given==estimate(sid,band,arm,log)
        if arm==2:cirange=intervals(given)
        totals.append(given)
        for prev in range(arm):
            joint=draws[arm]&draws[prev]
            count=int(np.sum((grades[arm]!=grades[prev])&joint))
            flips.append(dict(**ident(sid,band),stage='paid',arm=arm,slot='all',kind=f'overlap{prev}',
                              n=int(joint.sum()),changes=count))
    seen=draws.any(0)
    outcome=np.take_along_axis(grades,draws.argmax(0)[None,:,:],axis=0)[0]
    assert sum(z['cost']for z in totals)==int(draws.sum())
    needed={}
    for i in range(3):
        needed[f'missing{i}']=np.flatnonzero(~seen[i])
        needed[f'anchor{i}']=np.flatnonzero(seen[i])[:BLOCK]
    record=dict(folder=root.name,hash=digest(root/'done.json'),paid=totals,ci=cirange,unique=int(seen.sum()),
                purchased=int(draws.sum()),unused=int((~seen).sum()))
    return record,needed,outcome,profile,flips,timing


def check_rows(flips,label):
    print(label,'checked',sum(r['n']for r in flips),'changes',sum(r['changes']for r in flips))
    assert not any(r['changes']for r in flips),'A measured grade changed. Inspect before interpreting as a fixed table.'


def commit():
    setup=check_launch('paid',digest(LAUNCH))
    records={};todo={};checks=[]
    for sid in range(6):
        for band in range(4):
            key=f'{sid}_{band}'
            d=data(sid,band)
            r,req,_,prof,flips,timing=purchases(sid,band,setup,d)
            checks.extend(flips)
            records[key]=r;todo[key]=req
            print('verified',key,'paid',r['purchased'],'unused',r['unused'])
    io.write('euro/paid_checks.csv',checks)
    check_rows(checks,'paid')
    masks={k:save(mask(*map(int,k.split('_'))),**v)for k,v in todo.items()}
    print('commit',stamp(COMMIT,dict(launch=digest(LAUNCH),masks=masks,records=records,
         checks=digest(REPORT/'paid_checks.csv'))))


def validate():
    setup=check_launch('validation',digest(COMMIT))
    committed=load(COMMIT)
    views={};checks=[];bills=[];times=[];acquisitions=[];risks=[];validated={}
    for sid in range(6):
        for band in range(4):
            key=f'{sid}_{band}';t=ident(sid,band)
            d=data(sid,band)
            r,req,table,prof,flips,timing=purchases(sid,band,setup,d)
            # Lists vs tuples for intervals after JSON loading.
            import json
            assert json.loads(json.dumps(r))==committed['records'][key]
            checks.extend(flips);bills.extend(prof);times.append(timing)
            root,log,prof,flips,timing=unpack(sid,band,'validation',setup,d)
            checks.extend(flips);bills.extend(prof);times.append(timing)
            expected=[(a,i)for i in range(3) for a in ['missing','anchor']if len(req[a+str(i)])]
            assert len(log)==len(expected)
            for (a,i),event in zip(expected,log):
                assert event['phase']==a and event['arm']==(-1 if a=='missing'else -2)
                assert list(event['signals'])==[i]
                idx,y=event['signals'][i]
                np.testing.assert_array_equal(idx,req[a+str(i)])
                if a=='missing':table[i,idx]=y
                else:checks.append(dict(**t,stage='validation',arm=-2,slot=i,kind='anchor',
                                        n=len(y),changes=int((table[i,idx]!=y).sum())))
            y=table[0];m=int(y.sum())
            views[key]=table
            validated[key]=dict(folder=root.name,receipt=digest(root/'done.json'))
            print('measured',key,m,*[int(np.sum(y&~x))for x in table[1:]])
            for i,x in enumerate(table[1:]):
                reg=int((y&~x).sum());fix=int((x&~y).sum())
                main=r['ci']['marginal'][i];allci=r['ci']['study'][i];totalci=r['ci']['study'][-1]
                risks.append(dict(**t,side=i+1,m=m,old=int(x.sum()),t=reg,u=fix,gain=fix-reg,
                            ml=main[0],mh=main[1],sl=allci[0],sh=allci[1],tl=totalci[0],th=totalci[1],
                            marginal=int(main[0]<=reg<=main[1]),joint=int(allci[0]<=reg<=allci[1]),
                            total=int(totalci[0]<=m<=totalci[1])))
            for a in r['paid']:
                rate=[float(F(*v))for v in a['t']]
                err=[rate[i]-int((y&~x).sum())for i,x in enumerate(table[1:])]
                acquisitions.append(dict(**t,method=a['rule'],cost=a['cost'],batches=a['rounds'],j=a['j'],
                                q=float(F(*a['q'])),t1=rate[0],t2=rate[1],err1=err[0],err2=err[1],**a['info']))
    files={}
    for part,dataout in [('checks',checks),('billing',bills),('time',times),('arms',acquisitions),('cases',risks)]:
        io.write(f'euro/{part}.csv',dataout);files[part]=digest(REPORT/f'{part}.csv')
    check_rows(checks,'all')
    assert len(acquisitions)==96 and len(risks)==48 and len(views)==24
    h=save(BASE/'tables.npz',**views)
    print('validated',stamp(RESULT,dict(commit=digest(COMMIT),records=validated,views=h,files=files)))

if __name__=='__main__':
    {'launch':launch,'commit':commit,'validate':validate}[sys.argv[1]]()

