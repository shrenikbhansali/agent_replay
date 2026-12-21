"""408. Ex post audit of reachable results. Every action fixed in 406 before this program runs."""
from propose406 import init,index,options,parse,hand,render,BASE,execute,np,sys,sha,ROOT,write,read,time,collections
from skills399 import rows,csvfile,dump,OUT
from pool401 import unpack
from queryoracle import lookup,checks
from treeops import fields
def record(s,v,k):
    a=init(s,v,k);d=a.dest
    grade=read(d/'measured.json')
    assert grade['input']==sha(d/'complete.json')and grade['grade']==sha(ROOT/'src'/'assess406.py')
    assert grade['private']==checks('7',4)and all(sha(d/t)==h for t,h in grade['files'].items())
    z=read(d/'complete.json')
    assert z['inputs']==a.p and z['docs']==sha(d/'public.json')and z['comparison']==sha(d/'signatures.json')
    uid,b,h,elapsed=unpack(s,v,k);assert grade['parent']==h
    log=read(d/'public.json')
    cases=rows(d/'cases.csv')
    assert [(r['uid'],r['db'])for r in cases]==uid
    fx={t:np.array([int(r[t])for r in cases])for t in cases[0]if t not in ('uid','db')}
    return a,uid,log,fx,sha(d/'measured.json')
def make(a,log):
    ref=index(a);s0=time.monotonic()
    manual={};induced={};pay=collections.Counter()
    for u in a.dev:
        origin=[a.body[k][u]['sql']for k in BASE]
        X=[parse(q)if a.orig['obs'][u]['meta'][j][0]=='ok'else None for j,q in zip(a.vh,origin)]
        allowed=set().union(*(set(hand(q))for q in X))-set(origin)-{render(x)for x in X if x is not None}
        actual=options(a,u,ref)
        assert [e['sql']for e in actual[:4]]==log['orders'][u]['induced']
        assert [e['sql']in allowed for e in actual[:4]]==log['cover'][u]
        manual[u]=sorted(allowed)
        induced[u]={e['sql']:e for e in actual}
        assert len(induced[u])==len(actual)
        assert set(log['orders'][u]['manual'])<=allowed
        pay['manual']+=len(allowed);pay['learned']+=len(actual)
    pay['propose']=time.monotonic()-s0
    U={u:sorted(set(manual[u])|set(induced[u]))for u in a.dev}
    Q={i:{u:U[u][i]if i<len(U[u])else None for u in a.dev}for i in range(max(map(len,U.values())))}
    t=time.monotonic()
    rec,n=execute(dict(a.w,dev=a.dev),Q)
    assert n==sum(map(len,U.values()))
    pay.update({'cost':n,'execution':time.monotonic()-t})
    return manual,induced,{u:{q:rec[u][i][1]for i,q in enumerate(U[u])}for u in a.dev},dict(pay)
def process(s,v,k):
    a,uid,log,old,h=record(s,v,k)
    fixed,made,f,cost=make(a,log)
    T,_=lookup('7',4)
    vals=[];features=[]
    for i,u in enumerate(a.dev):
        t=T[u];yes={p for p,b in f[u].items()if t is not None and b is not None and b[t[0]]==t[1]}
        K=old['coverage'][i];B=old['base'][i]
        A=set(fixed[u])&yes;L=set(made[u])&yes
        def gain(set_):return int(bool(set_)and not K)
        def cat(q):
            r=made[u][q];op=a.bank[r['rule']]['op']
            return fields(op),len(op),r['dbs'],r['rule']
        fx=dict(manual=gain(A),induced=gain(L),both=gain(A and L),either=gain(A|L),
            fixed_alone=gain(A and not L),learned_alone=gain(L and not A),novel=gain(L-A),
            multi=gain([q for q in L if cat(q)[1]>1]),projection=gain([q for q in L if cat(q)[0]=='expressions']),
            repeated=gain([q for q in L if cat(q)[2]>=2]),tied=gain(len(L)>1),manual_cost=len(fixed[u]),induced_cost=len(made[u]))
        assert fx['manual']+fx['induced']==fx['both']+fx['either']
        assert fx['induced']>=old['induced_prefix_4_added'][i]and fx['manual']>=old['manual_prefix_4_added'][i]
        for label in ['induced','frequency']:
            best=log['orders'][u][label]
            for n in (1,4):
                tag=label+'_prefix_'+str(n)
                sel=log['choices'][tag][i];j=sel['send']
                added=gain(yes&set(best[:n]))
                assert added==old[tag+'_added'][i]
                if j<3:
                    assert not old[tag+'_change'][i]
                    win=0
                else:
                    x=sel['pool'].index(j);q=best[x]
                    win=int(q in yes)
                    if win:
                        m,l,r,op=cat(q)
                        features.append(dict(train=v,size=s,k=k,uid=u,db=uid[i][1],policy=tag,kind=m,clauses=l,
                            rule=op,support=r,distinct=int(q not in fixed[u]),exclusive=int(not A),
                            same_answer_count=len(A),alternatives=len(L),rank=x+1))
                assert win==old[tag+'_recovered'][i]
                fx[tag+'_exclusive']=int(win and not A)
                fx[tag+'_shared']=int(win and A!=set())
                fx[tag+'_uniqueaccess']=int(added and not A)
                if label=='induced':assert fx[tag+'_exclusive']<=old[tag+'_newwin'][i]
        vals.append(fx)
    X={g:np.array([t[g]for t in vals])for g in vals[0]}
    old.update({'all_'+k:v for k,v in X.items()})
    print('reach',s,v,k,*[int(X[t].sum())for t in ('induced','manual','both','learned_alone','fixed_alone',
          'induced_prefix_4_exclusive','induced_prefix_4_shared')],cost,flush=True)
    return uid,old,h,cost,features
def run(s,v):
    d=OUT/f'full408_{s}_{v}';d.mkdir(exist_ok=True)
    assert not(d/'complete.json').exists()
    ref=None;X={};proof={};calls=[];corrections=[];scores=[]
    for k in (3731,3732,3733):
        uid,x,h,w,Z=process(s,v,k)
        if ref is None:ref=uid
        assert ref==uid
        X[k]=x;proof[str(k)]=h;calls.append(dict(size=s,train=v,k=k,**w));corrections.extend(Z)
        scores.append(dict(size=s,train=v,k=k,**{k:int(t.sum())for k,t in x.items()}))
    csvfile(d/'cost.csv',calls);csvfile(d/'fixes.csv',corrections);csvfile(d/'counts.csv',scores)
    db=np.array([g for u,g in uid])
    for name,ks in [('pilot',[3731]),('repeats',[3732,3733]),('all',[3731,3732,3733])]:
        Z={k:np.mean([X[j][k]for j in ks],0)for k in x}
        out=dump(d,name,db,np.ones(len(db),bool),Z)
        for key in ['induced_prefix_4_gain','manual_hand_4_gain','induced_prefix-manual_hand_4',
                    'induced-frequency_prefix_4_chosen','all_induced_prefix_4_exclusive','all_manual','all_induced']:
            print(name,s,v,key,*[round(out[key][g]*100,3)for g in ('mean','low','high')])
    print('frozen',s,v,write(d/'complete.json',dict(input=proof,grade=sha(ROOT/'src'/'all408.py'),
        plan=sha(ROOT/'notes'/'408_reach_pre.md'),private=checks('7',4),files={p.name:sha(p)for p in d.glob('*.csv')})))
if __name__=='__main__':run(*sys.argv[1:])

