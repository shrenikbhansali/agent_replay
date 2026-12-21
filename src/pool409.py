"""Aggregate 409 after every fixed library ablation matches its previous history exactly."""
from queryoracle import checks
from skills399 import table,path,rows,sha,ROOT,read,write,OUT,csvfile,dump,sys,np
import itertools
def data(s,v,k):
    d=path(s,v,k)/'drop409'
    z=read(d/'grade.json')
    assert z['source']==sha(d/'complete.json')and z['private']==checks('7',4)
    assert z['grade']==sha(ROOT/'src'/'grade409.py')and z['parent']==sha(d.parent/'support406'/'measured.json')
    assert all(sha(d/t)==h for t,h in z['files'].items())
    uid,p,_=table(s,v,k)
    a=rows(d/'cases.csv')
    assert uid==[(q['uid'],q['db'])for q in a]
    X={g:np.array([int(q[g])for q in a])for g in a[0]if g not in ('db','uid','rule')}
    assert np.array_equal(X['all_chosen'],p['prefix_gate_chosen'])
    for f in ('gain','fix','harm','change'):assert np.array_equal(X['all_'+f],X['contribution_'+f]+X['remaining_'+f])
    return uid,X,sha(d/'grade.json')
def run():
    d=OUT/'omit409';d.mkdir(exist_ok=True)
    assert not(d/'complete.json').exists()
    idx=None;proof={};allx={};vals=[]
    for s,v,k in itertools.product('71','DM',[3731,3732,3733]):
        ids,X,h=data(s,v,k)
        if idx is None:idx=ids
        assert idx==ids
        tag=s+v
        allx[tag,k]=X;proof[tag+str(k)]=h
        vals.append(dict(setting=tag,k=k,**{g:int(x.sum())for g,x in X.items()}))
    csvfile(d/'seeds.csv',vals)
    db=np.array([g for u,g in idx])
    for name,ks in [('pilot',[3731]),('repeats',[3732,3733]),('all',[3731,3732,3733])]:
        Z={tag+'_'+g:np.mean([allx[tag,k][g]for k in ks],0)for tag in ['7M','7D','1M','1D']for g in X}
        out=dump(d,name,db,np.ones(len(db),bool),Z)
        for tag in ['7M','7D','1M','1D']:
            for key in ('all_gain','contribution_gain','single_gain','all-without','all-others','all-manual'):
                print('check',name,tag,key,*[round(out[tag+'_'+key][m]*100,3)for m in ('mean','low','high')],flush=True)
    print('frozen',write(d/'complete.json',dict(input=proof,grade=sha(ROOT/'src'/'pool409.py'),files={p.name:sha(p)for p in d.glob('*.csv')})))
if __name__=='__main__':run()

