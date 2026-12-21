"""Aggregate the crossed-library controls after hash validation and paired-seed averaging."""
from skills399 import table,path,rows,np,read,sha,write,csvfile,dump,sys,ROOT,OUT
from queryoracle import checks
def unpack(s,v,k):
    uid,ref,h=table(s,v,k)
    d=path(s,v,k)/'control401'
    z=read(d/'measured.json')
    assert z['parent']==h and z['grade']==sha(ROOT/'src'/'grade401.py')and z['private']==checks('7',4)
    assert z['input']==sha(d/'complete.json')
    a=read(d/'complete.json')
    assert a['docs']==sha(d/'public.json')and a['comparison']==sha(d/'signatures.json')
    assert all(sha(d/t)==w for t,w in z['files'].items())
    t=rows(d/'cases.csv')
    assert uid==[(r['uid'],r['db'])for r in t]
    X={k:np.array([int(r[k])for r in t])for k in t[0]if k not in ('uid','db')}
    Y={'base':X['base'],'fourth':X['extraLM']}
    for p in ('prior_prefix','prior_hand','frequent_prefix','frequent_hand','fixed_hand','fixed_prefix','learned_prefix','learned_hand'):
        for n in (1,4):
            for m in ('chosen','gain','change','recovered','lost','added','extra','overfourth'):
                key=f'{p}_{n}_{m}';Y[key]=X[key]
                if m in ('chosen','added','extra'):
                    for label in ['prior_prefix','fixed_hand','learned_prefix','learned_hand']:
                        if label!=p:Y[f'{label}-{key}']=X[f'{label}_{n}_{m}']-X[key]
    for f,g in [('base','base'),('prior_prefix_4_chosen','prefix_gate_chosen'),('prior_prefix_4_added','access')]:
        assert np.array_equal(X[f],ref[g])
    for m in ('chosen','added','extra'):Y['prior4-prior1_'+m]=Y['prior_prefix_4_'+m]-Y['prior_prefix_1_'+m]
    return uid,Y,sha(d/'measured.json'),a['elapsed']
def run(s):
    d=OUT/('fixed401_'+s);d.mkdir(exist_ok=True)
    assert not(d/'complete.json').exists()
    ref=None;seed=[];proof={};X={}
    for v in 'DM':
        for k in [3731,3732,3733]:
            uid,x,h,t=unpack(s,v,k)
            if ref is None:ref=uid
            assert ref==uid
            proof[v+str(k)]=h;X[v,k]=x
            seed.append(dict(size=s,train=v,seed=k,elapsed=t,**{k:int(y.sum())for k,y in x.items()}))
    csvfile(d/'perseed.csv',seed)
    db=np.array([g for u,g in uid])
    for name,ks in [('pilot',[3731]),('replica',[3732,3733]),('all',[3731,3732,3733])]:
        Z={v+'_'+key:np.mean([X[v,k][key]for k in ks],0)for v in 'DM'for key in x}
        Z.update({'M-D_'+key:Z['M_'+key]-Z['D_'+key]for key in x})
        out=dump(d,name,db,np.ones(len(db),bool),Z)
        for v in 'DM':
            for m in ['prior_prefix_4_gain','fixed_hand_4_gain','prior_prefix-fixed_hand_4_chosen','prior_prefix_1_gain',
                      'prior_prefix-fixed_hand_1_chosen','learned_prefix-fixed_prefix_4_chosen','learned_hand-fixed_hand_4_chosen']:
                print(name,s,v,m,*[round(100*out[v+'_'+m][w],3)for w in ['mean','low','high']])
    print('frozen',s,write(d/'complete.json',dict(inputs=proof,files={p.name:sha(p)for p in d.glob('*.csv')},
             code=sha(ROOT/'src'/'pool401.py'))))
if __name__=='__main__':run(sys.argv[1])

