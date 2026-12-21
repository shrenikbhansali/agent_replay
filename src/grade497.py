"""Evaluate previous actions as evidence or an addressable relation. Consume only committed arms."""
from service497 import ROOT,DOC,OUT,PARTS,sha,read,write,sys,os,Path,load,locked,place
from anchor496 import OUT as PRE,board
from grade496 import view,execute,target,REF,sources as grade_source,SECRET,csvfile,dump,np
from collections import Counter,defaultdict
from refresh import normalize
import csv
ALL=''.join(PARTS)
def labels():
    z=read(PRE/'graded.json')
    assert z['source']==grade_source()and all(sha(PRE/f)==v for f,v in z['files'].items())
    truth=read(REF);assert truth['files']==grade_source()
    t={v['uid']:v for v in csv.DictReader(open(SECRET/'turns.csv'))}
    assert set(t)==set(truth['targets'])
    return truth['targets'],t
def inputs():return {s.name:sha(s)for s in [Path(__file__),DOC,PRE/'graded.json']+[
    ROOT/'src'/(f+'.py')for f in ('service497','grade496','schoolscore','sql_guard','schema_load','draftexec','querystats')]}
def outcomes(ev,actors,z):
    x={};states=Counter();diag={}
    for name in actors:
        q=ev[name]
        for p in ALL+'B':
            (meta,fp)=q[p]
            x[name,p+'_acc']=target(z,fp)
            x[name,p+'_valid']=int(fp is not None)
            x[name,p+'_empty_hit']=int(meta[2]==0 and x[name,p+'_acc'])
            states[name,p,meta[0]]+=1
        for pair in ('TN','AN','AT','AJ','JT','AQ','QT','QN','VA','VT','VB'):
            a,b=pair
            for value in ['acc','valid','empty_hit']:
                x[name,a+'-'+b+'_'+value]=x[name,a+'_'+value]-x[name,b+'_'+value]
            y=x[name,a+'_acc'];t=x[name,b+'_acc']
            x[name,a+'-'+b+'_rescued']=int(y and not t)
            x[name,a+'-'+b+'_hurt']=int(t and not y)
    return x,states
def aggregate(d,values,rows,actors):
    db=np.array([q['db']for q in rows])
    keys=sorted(set(f for a,f in values))
    fx={};logs=[];by=[]
    for family in 'DM':
        group=[v for v in actors if v.startswith(family)]
        for name in keys:fx[family+'_'+name]=np.stack([values[v,name]for v in group]).mean(0)
    for f in keys:fx['M-D_'+f]=fx['M_'+f]-fx['D_'+f]
    for k in ('sparc','cosql'):
        main=np.array([v['corpus']==k for v in rows])
        mask=dict(all=main)
        for label in ('scored','correct','incorrect','executable','same_wording','clarified','short','long','foreign',
                      'new_goal','new_request','prior_dev','nonempty'):
            mask[label]=main&np.array([bool(t[label])for t in rows])
        for label,z in mask.items():
            if not z.any():continue
            res=dump(d,k+'_'+label,db,z,fx)
            if label=='all':
                print(k,z.sum(),len(set(db[z])),[(f,round(100*res[f]['mean'],2))for f in
                    ('D_A-T_acc','M_A-T_acc','M-D_A-T_acc','M-D_A-J_acc','M-D_V-A_acc')],flush=True)
            for name in actors:logs.append(dict(corpus=k,panel=label,actor=name,n=int(z.sum()),
                **{f:values[name,f][z].mean()for f in keys}))
        for b in sorted(set(db[main])):
            z=main&(db==b)
            by.append(dict(corpus=k,db=b,n=int(z.sum()),**{f:v[z].mean()for f,v in fx.items()if f.endswith('_acc')}))
    csvfile(d/'draws.csv',logs);csvfile(d/'db.csv',by)
def run(m,w):
    z=load();doc=board();cases=doc['cases'];root=place(m,w)
    assert not (root/'graded.json').exists()
    seal,s=locked(m,w);names=seal['actors'];assert set(s)==set(names)
    truth,meta=labels();other=z['turns'];work=view(cases);work['dev']=list(other)
    q={(actor,k):{u:r['program']for u,a in val.items()for r in [a[k]]}for actor,val in s.items()for k in ALL}
    for actor,val in s.items():q[actor,'B']={u:a['V']['sql']for u,a in val.items()}
    for v in q.values():assert set(v)==set(other)
    results,n=execute(work,q)
    rows=[];data=defaultdict(list);states=Counter();groups=defaultdict(set)
    for u,r in other.items():groups[r['corpus'],r['db'],cases[r['group']]['messages'][r['j']]].add(u)
    for u,r in other.items():
        text=cases[r['group']]['messages'][r['j']]
        old=meta[r['prev']];valid=truth[r['prev']]is not None
        heard=int(old['reward']);allowed=z['exports'][r['prev']]is not None
        identical=groups[r['corpus'],r['db'],text]
        rows.append(dict(uid=u,group=r['group'],db=r['db'],corpus=r['corpus'],j=r['j'],
            same_wording=int(len(identical)>1),correct=int(valid and heard),incorrect=int(valid and not heard),
            executable=int(allowed),clarified=int('|'in text),short=int(len(normalize(text).split())<=5),long=int(len(normalize(text).split())>5),
            scored=int(truth[u]is not None),nonempty=int(truth[u]is not None and int(meta[u]['empty'])==0),
            prior_dev=int(meta[u]['prior']=='dev'),new_goal=1-int(meta[u]['goal_copy']),new_request=1-int(meta[u]['repeat']),
            foreign=int(r['group']!=other[r['other']]['group'])))
        y,st=outcomes({actor:{k:results[u][actor,k]for k in ALL+'B'}for actor in names},names,truth[u])
        states.update(st)
        for actor in names:
            for k in ALL:
                ans=s[actor][u][k]
                for f in ('inp','out','compiled','invoked'):y[actor,k+'_'+f]=ans[f]
                y[actor,k+'_cut']=int(not ans['eos'])
            for k in ('AT','AJ','AQ','VA','VT','TN'):
                y[actor,k[0]+'-'+k[1]+'_same']=int(s[actor][u][k[0]]['program']==s[actor][u][k[1]]['program'])
            if not allowed:
                assert not s[actor][u]['V']['compiled']
            if not s[actor][u]['V']['compiled']:assert y[actor,'V-B_acc']==0
        for k,v in y.items():data[k].append(v)
    arr={k:np.array(v,dtype=float)for k,v in data.items()}
    assert all(len(x)==len(other)for x in arr.values())
    csvfile(root/'groups.csv',rows)
    csvfile(root/'status.csv',[dict(actor=a,arm=k,status=t,n=v)for (a,k,t),v in sorted(states.items())])
    np.savez_compressed(root/'raw.npz',**{'_'.join(k):v for k,v in arr.items()})
    aggregate(root,arr,rows,names)
    print(write(root/'graded.json',dict(inputs=inputs(),executions=n,seal=sha(root/'seal.json'),files={
        p.name:sha(p)for p in [root/'raw.npz',*sorted(root.glob('*.csv'))]})))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
