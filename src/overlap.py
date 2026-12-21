"""373. Decompose team success on the frozen policies in 368."""
from matrix368 import dst,read,write,sha,KEYS,DEPLOY,TRAIN,ROOT
from querystats import dump,csvfile
import numpy as np,csv,collections,sys,itertools
def decomp(y,chosen,eq,empty=None,tags=DEPLOY):
    n,k=y.shape
    assert len(chosen)==n and np.max(y)<=1 and np.min(y)>=0
    c=y.sum(1);v=(c>=1).astype(int)
    m=v-chosen
    assert np.all((m>=0)&(m<=1))
    valid=(eq>=0);distinct=np.array([len(set(q)-{-1})for q in eq])
    z=dict(single=c/k,sum=c,union=v,duplicate=c-v,miss=m,chosen=chosen,distinct=distinct,valid=valid.sum(1),
        feasible=valid.max(1).astype(int),diverse=(distinct>=2).astype(int),allvalid=valid.min(1).astype(int))
    if empty is not None:
        good=(y*(1-empty))
        z.update(nonempty=good.max(1),single_nonempty=good.mean(1),duplicate_nonempty=good.sum(1)-good.max(1))
    assert np.array_equal(z['sum']-z['duplicate']-z['miss'],z['chosen'])
    for j in range(k+1):z['count'+str(j)]=(c==j).astype(int)
    for j,t in enumerate(tags):
        z['route'+t]=y[:,j]
        z['only'+t]=y[:,j]*(c==1)
    for j in range(2,k):
        rows=[]
        for a in itertools.combinations(range(k),j):
            rows.append(y[:,a].max(1))
            z['cover'+''.join(tags[i]for i in a)]=rows[-1]
        z['uniform'+str(j)]=np.mean(rows,axis=0)
    return z
def contrasts(s,table,pairs):
    fx={}
    for key,t in table.items():
        for f,x in t.items():fx[key+'_'+f]=x
    for u,v in pairs:
        for f,x in table[u].items():fx[u+'-'+v+'_'+f]=x-table[v][f]
    return fx
def transition(a,b,k=3):
    g=np.zeros((k+1,k+1),int)
    np.add.at(g,(a,b),1)
    return g
def original(s):
    p=dst(s);src=read(p/'scores.json')
    assert all(sha(p/f)==h for f,h in src['data'].items())
    w=read(p/'observed.json')
    rows=list(csv.DictReader(open(p/'cases.csv')))
    assert [q['uid']for q in rows]==w['dev']
    db=np.array([q['db']for q in rows])
    keys=KEYS
    eq=np.array([w['obs'][u]['eq'][0][:-1]for u in w['dev']])
    empty=np.array([[st[2]==0 for st in w['obs'][u]['meta'][:-1]]for u in w['dev']])
    z={};T=[]
    for t in TRAIN:
        cols=[keys.index(t+'.'+g)for g in DEPLOY]
        y=np.array([[int(q[keys[j]])for j in cols]for q in rows])
        chosen=np.array([int(q['w'+t+'_set'])for q in rows])
        z[t]=decomp(y,chosen,eq[:,cols],empty[:,cols])
        assert list(z[t]['union'])==[int(q['w'+t+'_ceiling'])for q in rows]
    pairs=[('M','D'),('X','D'),('M','X'),('DM','D'),('DM','M'),('D','U')]
    for u,v in pairs:
        a=z[v]['sum'];b=z[u]['sum']
        tr=transition(a,b)
        T.extend([dict(before=v,after=u,num=row,**{str(j):int(val)for j,val in enumerate(cells)})for row,cells in enumerate(tr)])
        if (u,v)==('M','D'):print('transition',s,tr.tolist())
    fx=contrasts(s,z,pairs)
    p=p/'overlap373';p.mkdir(exist_ok=True);assert not (p/'evidence.json').exists()
    csvfile(p/'transitions.csv',T)
    x=dump(p,'groups',db,np.ones(len(db),bool),fx)
    for h in ('routeD','routeM','routeX','single','uniform2','coverDM','sum','duplicate','union','miss','chosen','nonempty','single_nonempty','distinct','valid','diverse'):
        y=x['M-D_'+h]
        print('change',s,h,*[round(100*y[t],2)for t in ('mean','low','high')],y['better'],y['worse'])
    print('frozen',write(p/'evidence.json',dict(analysis=sha(ROOT/'src'/'overlap.py'),parent=sha(p.parent/'scores.json'),
        groups=sha(p/'groups.csv'),transitions=sha(p/'transitions.csv'))))
if __name__=='__main__':original('1');original('7')
