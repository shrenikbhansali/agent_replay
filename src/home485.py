"""Re-execute locked final ALFWorld keys at every installation using the complete action tape."""
import agent_signals
import grade478 as g
from grade478 import np,ROOT,OUT,sha,read,write,Path,os,csvfile,dump
def profile(keys,bind,S):
    n,k=keys.shape
    assert bind.shape==(n,k,k) and S.shape==(n,k)
    i=np.arange(n)[:,None,None];row=np.arange(k)[None,:,None]
    policy=bind[i,row,keys[:,None,:]]
    assert np.all(np.sort(policy,axis=1)==np.arange(k)[None,:,None])
    R=S[i,policy]
    A=R.diagonal(axis1=1,axis2=2).mean(1)
    B=R.mean((1,2))
    X=(k*B-A)/(k-1)
    V=A-B
    changed=(keys[:,:,None]!=keys[:,None,:]).mean((1,2))
    diversity=(R[:,:,:,None]!=R[:,:,None,:]).any(axis=1).mean((1,2))
    assert np.allclose(B,S.mean(1))
    assert np.allclose(X,R[:,~np.eye(k,dtype=bool)].mean(1))
    assert (np.abs(V)<=diversity+1e-10).all() and (diversity<=changed+1e-10).all()
    return dict(A=A,B=B,V=V,X=X,changed=changed,diversity=diversity)
def run():
    src=OUT/'all';d=ROOT/'results/program/485/home'
    assert not (d/'graded.json').exists()
    doc=g.load();a=read(src/'graded.json')
    assert a['source']==sha(Path(g.__file__)) and a['policy']==sha(src/'seal.json')
    assert all(sha(src/f)==h for f,h in a['files'].items())
    rec,proof=g.tape([t['job']for t in a['executions']],doc)
    assert proof==a['executions']
    lock=g.locked('all');arms=g.pars('all')
    U,Y,S,C,r,novel,fresh,R,order=g.basemetrics(doc,rec)
    runs,base,*_=g.run_metrics(doc,rec,lock,arms)
    bind=R.argsort(-1);I=np.arange(len(U));T={};rows=[]
    panels=dict(all=np.ones(len(r),bool),novel=novel,unseen=fresh)
    for arm in arms:
        def choose(k):return np.array([lock['keys'][u][arm][k]for u in U])
        keys={str(k):np.stack([choose(str(k)+str(j))for j in range(6)],1)for k in [1,3,6]}
        for k in 'DM':keys['binder'+k]=R[I,:,choose(k)]
        keys['zero']=np.repeat(choose('D')[:,None],6,1)
        keys['script']=R[I,:,Y]
        T[arm]={}
        for k,v in keys.items():
            m=profile(v,bind,S)
            assert np.allclose(m['A'],base['script']if k=='script'else runs[arm][k+'_native'])
            if k=='zero':assert np.allclose(m['V'],0)
            for p,ix in panels.items():rows.append(dict(actor=arm,method=k,panel=p,**{j:t[ix].mean()for j,t in m.items()}))
            T[arm].update({k+'_'+j:t for j,t in m.items()})
    data={};d.mkdir(parents=True,exist_ok=True)
    for v in 'BDMUP':
        group=[x for a,x in T.items()if a.startswith(v)]
        for k in group[0]:data[v+'_'+k]=np.stack([x[k]for x in group]).mean(0)
    for a,b in [('P_6','U_6'),('P_6','M_6'),('U_6','M_6'),('P_6','M_binderM'),('U_6','M_binderM'),
                ('P_6','D_binderD'),('P_6','P_script'),('M_6','M_binderM')]:
        for j in ('A','V','diversity','changed'):
            data[a+'-vs-'+b+'_'+j]=data[a+'_'+j]-data[b+'_'+j]
        assert np.allclose(data[a+'-vs-'+b+'_A'],data[a+'-vs-'+b+'_V'])
    for p,ix in panels.items():dump(d,p,r,ix,data)
    csvfile(d/'draw.csv',rows)
    print(write(d/'graded.json',dict(source=sha(Path(__file__)),parent=sha(src/'graded.json'),
        files={p.name:sha(p)for p in sorted(d.glob('*.csv'))})))
if __name__=='__main__':
    os.umask(0o077);run()
