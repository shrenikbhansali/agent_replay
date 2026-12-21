"""354. Bounded local execution of one fresh generation per held request."""
from schoolcheck import outputdir,access,ARMS
from school import ROOT,DEST,HOME,sha,read,write,loc,prompts
from querystats import boot,dump,csvfile,rows,raw
from queryoracle import lookup
from draftexec import bounded,connect,extract,stored_objects,fixed,solve,partition,SRC,OUT,selftest
from pathlib import Path
import collections,sys,zipfile,tempfile,numpy as np
def execute(v,queries):
    selftest()
    assert sha(SRC)==v['table']
    dbhash={v['db']:v['sha']for v in read(OUT/'inventory_train.json')}
    bydb=collections.defaultdict(list)
    for u in v['dev']:bydb[v['work'][u]['db']].append(u)
    result={};spent=0
    with tempfile.TemporaryDirectory()as tmp,zipfile.ZipFile(SRC)as z:
        for db,us in sorted(bydb.items()):
            p,fp=extract(z,db,Path(tmp));assert fp==dbhash[db]
            c=bounded(connect(p));copy=fixed(c)
            for u in us:
                programs={k:q[u]for k,q in queries.items()}
                cache={q:solve(c,q) for q in dict.fromkeys(programs.values())}
                result[u]={k:cache[q]for k,q in programs.items()}
                spent+=sum(q is not None for q in cache)
            copy.close();c.close();stored_objects.cache_clear();p.unlink()
    return result,spent
def available(m,w):
    v,x,o=raw(m,w);t,f=lookup(m,w)
    history=rows(m,w,('main',))
    ids=v['dev']
    y=np.array([[int(t[u]is not None and j is not None and j[t[u][0]]==t[u][1])for j in f[u]]for u in ids])
    choice=np.array(history['B']['dev'])
    return dict(typed=y[:,1],attainable=y.max(1),pick=y[np.arange(len(ids)),choice])
def results(v,q,t):
    output,c=execute(v,q)
    ids=v['dev'];Y={};E={};N={}
    for k in q:
        Y[k]=[];E[k]=[];N[k]=[]
        for u in ids:
            meta,ans=output[u][k]
            Y[k].append(int(t[u]is not None and ans is not None and ans[t[u][0]]==t[u][1]))
            E[k].append(int(meta[0]=='ok'))
            N[k].append(int(meta[2]==0))
        Y[k]=np.array(Y[k]);E[k]=np.array(E[k]);N[k]=np.array(N[k])
    return Y,E,N,c
def grade(m,w,size,seed):
    folder=outputdir(m,w,size,seed)
    doc=read(folder/'verified.json')
    assert doc['verifier']==sha(ROOT/'src'/'schoolcheck.py')
    v,x,o=raw(m,w);t,f=lookup(m,w)
    hi=available(m,w);lo=available(size,w)
    prop={};stats=[]
    for k in ARMS:
        d,a,r=access(m,w,k,size,seed)
        cell=doc['arms'][k]
        assert cell['stats']['key']==sha(d/'complete.json')
        prop[k]=cell['queries']
    Y,E,N,total=results(v,prop,t)
    ids=v['dev'];db=np.array([v['work'][u]['db']for u in ids])
    fx=dict(**Y,old_typed=lo['typed'],old_best=lo['attainable'],old_pick=lo['pick'],
        teacher=hi['pick'],teacher_best=hi['attainable'])
    fx['control_diff']=Y['base']-lo['typed']
    for k in ARMS:
        wins=Y[k]
        rep=(1-lo['attainable'])*wins
        absent=lo['attainable']*(1-wins)
        fx[k+'_base']=wins-Y['base']
        fx[k+'_old_pick']=wins-lo['pick'];fx[k+'_teacher']=wins-hi['pick']
        fx[k+'_old_best']=wins-lo['attainable']
        fx[k+'_outside']=rep;fx[k+'_inside_miss']=absent
        fx[k+'_nonempty']=wins*(1-N[k])
        stats.append(dict(arm=k,**doc['arms'][k]['stats'],success=int(wins.sum()),rate=wins.mean(),
            empty_success=int((wins*N[k]).sum()),ran=int(E[k].sum()),inaccessible=int(rep.sum()),missed=int(absent.sum())))
    for s in ('all','equal'):
        fx['gain_'+s]=Y['B'+s]-Y['P'+s]
        fx['nonempty_gain_'+s]=fx['B'+s+'_nonempty']-fx['P'+s+'_nonempty']
        fx['gain_outside_'+s]=fx['gain_'+s]*(1-lo['attainable'])
    csvfile(folder/'summary.csv',stats)
    csvfile(folder/'cases.csv',[dict(uid=u,db=db[j],**{k:a[j]for k,a in fx.items()})for j,u in enumerate(ids)])
    out=dump(folder,'groups',db,np.ones(len(db),bool),fx)
    print('graded',m,w,size,seed,'evaluated',total,'out of',len(db)*len(ARMS))
    for k in ('old_typed','base','old_pick','old_best','teacher','Ball','Pall','Bequal','Pequal','Ball_base',
        'Ball_old_best','Ball_outside','Ball_inside_miss','gain_all','gain_equal','nonempty_gain_all','nonempty_gain_equal'):
        print('score',size,k,*[round(float(out[k][t])*100,2)for t in ('mean','low','high')],out[k]['better'],out[k]['worse'])
    print('saved',write(folder/'scores.json',dict(files={q.name:sha(q)for q in [
        folder/f for f in ('verified.json','groups.csv','summary.csv','cases.csv')]+[ROOT/'src'/'schoolscore.py']},total=total)))
if __name__=='__main__':grade(sys.argv[1],int(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
