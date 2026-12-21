"""Independent replay of 330 parameters and terminal choices on the same public observations."""
from oneread import fit_data,truth,read,write,sha,ROOT,label,files330,path,signature,lotto,variants,arr,torch
import os,sys,numpy as np
from pathlib import Path
def get(m,p):
    d,=[r for r in (ROOT/'runs').glob(label(m,p)+'_*')if(r/'complete.json').exists()]
    z=read(d/'complete.json')
    sig=read(d/'hashes.json')
    for s in files330():assert sha(s)==sig[s.name]==sha(d/'code'/s.name)
    def access(k):
        f=d/(k+'.npz');assert sha(f)==z['files'][k]
        with np.load(f,allow_pickle=False)as q:return dict(q.items())
    return d,z,*[access(k)for k in ('sample','coeff','predict')]
def check(m,p):
    d,z,V,U,P=get(m,p)
    torch.set_num_threads(3)
    u=fit_data(m,p,device='cpu')
    assert u.sig==z['sources']and z['dev']==u.z['dev']and z['verification']==sha(path(p,'checked'))
    y=truth(p,u.z);n=u.n
    base=arr(u.base[n:])
    assert np.array_equal(P['prior'],base.argmax(1))
    assert np.array_equal(P['network'],arr(u.raw[n:]).argmax(1))
    cases=set(('prior','network'));maxerr=0.
    for name,lic in variants().items():
        log=read(d/(name+'_commit.json'))
        for k,s in log.items():assert signature(V[k])==s
        for k in log:
            if not k.endswith('_p'):continue
            q=V[k];h=k[:-2];b=n//int(h.split('_')[1])
            assert h+'_a'in log and np.array_equal(V[h+'_a'],lotto(q,b,z['rolls']))
            a=V[h+'_a'];j,i=np.where(a>=0);r=V[h+'_r']
            assert np.array_equal(a<0,r<0)and np.array_equal(r[j,i],y[i,a[j,i]])
        for tag,t in z['reports'][name]['rows'].items():
            a=P[tag];cases.add(tag)
            if tag==name+'_all':
                assert a.shape==(1,len(base))and t['regret']==[0.]
            else:
                assert a.shape==(z['rolls'],len(base))and len(t['regret'])==len(a)
                assert np.allclose(t['attempt'],V[tag.rsplit('_',1)[0]+'_r'].clip(min=0).sum(1)/t['cost'])
            assert a.min()>=0 and a.max()<4
            parts={'base':base}
            for role,rate in zip('wrm',lic):
                if rate>0.:
                    w=U[tag+'_'+role]
                    if role=='m':
                        assert w.shape==(n,4)and abs(w.sum(1)).max()<1e-8
                        X=arr(u.K[n:])
                    else:
                        X=arr(u.bank[role][n:])
                        if role=='w':
                            assert abs(w.mean(0)-arr(u.wt).mean(0)).max()<1.e-10
                            w=w[1]-w[0]
                    parts[role]=X@w
            score=sum(parts.values())
            maxerr=max(maxerr,float(abs(score-U[tag+'_score']).max()))
            assert maxerr<1.e-8 and np.array_equal(score.argmax(1),a[0]),(tag,maxerr)
            if tag==name+'_all':
                for role,g in parts.items():
                    for kind,s in [('drop',score-g),('only',g)]:
                        h=name+'_'+kind+'_'+role
                        # Empty content can induce exact ties under some forced deletions.
                        assert np.max(s.max(1)-s[np.arange(len(s)),P[h]])<1.e-9
                        cases.add(h)
    assert set(P)==cases
    assert not (d/'audit.json').exists()
    note=dict(source=sha(d/'complete.json'),job=os.environ['SLURM_JOB_ID'],file=sha(Path(__file__)),maxerr=maxerr,cases=len(cases))
    print('verified',d.name,n,maxerr,len(cases),write(d/'audit.json',note),flush=True)
if __name__=='__main__':
    for m in sys.argv[1:]:
        for p in 'AB':check(m,p)

