"""121 output fix. The label count from the core is inner_j. The total
label count for the complete fit includes D paid profiles as well.
Read the original locked requests and receipts without changing them.
"""
from learned_stage import *

def validate():
    setup=check_launch('validation',digest(COMMIT))
    committed=load(COMMIT)
    views={};checks=[];bills=[];times=[];acquisitions=[];risks=[];validated={}
    for sid in range(6):
        for band in range(2):
            key=f'{sid}_{band}';t=ident(sid,band)
            d=data(sid,band)
            r,req,table,prof,flips,timing=purchases(sid,band,setup,d)
            # Recover the same independently checked acquisitions.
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
                risks.append(dict(**t,side=i+1,m=m,old=int(x.sum()),t=reg,u=fix,gain=fix-reg))
            for arm,a in enumerate(r['paid']):
                rate=np.array(a['estimate']);raw=np.array(a['raw'])
                q=float(F(*a['q']));truth=(y&~table[1:]).sum(1)
                for variant,est in [('raw',raw),('adjusted',rate),('clipped',np.clip(rate,0,q))]:
                    err=est-truth
                    ancillary={('inner_'+k if k in ('q','j')else k):v for k,v in a['info'].items()}
                    acquisitions.append(dict(**t,method=a['rule'],variant=variant,cost=a['cost'],batches=a['rounds'],j=a['j'],
                                q=q,t1=est[0],t2=est[1],err1=err[0],err2=err[1],balance=a['balance'],cpu=a['cpu'],
                                rank=a['rank'],eigen=a['low'],recheck=r['replay'][arm],**ancillary))
    files={}
    for part,dataout in [('checks',checks),('billing',bills),('time',times),('arms',acquisitions),('cases',risks)]:
        io.write(f'learned/{part}.csv',dataout);files[part]=digest(REPORT/f'{part}.csv')
    check_rows(checks,'all')
    assert len(acquisitions)==72 and len(risks)==24 and len(views)==12
    h=save(BASE/'tables.npz',**views)
    print('validated',stamp(RESULT,dict(commit=digest(COMMIT),records=validated,views=h,files=files,reader=digest(Path(__file__)))))

if __name__=='__main__':validate()
