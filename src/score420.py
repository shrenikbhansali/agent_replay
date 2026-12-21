"""420. Reproduce every submission before opening the development graph oracle."""
from rule420 import ROOT,HERE,sha,read,write,np,sys,dest,sources,choose,prepare,load,checked,GROUPS
from work420 import DOM,signature,valid,part
from refreshscore import checktruth
from querystats import csvfile
import itertools
def folder(s,k):return HERE/f'results_{s}_{k}'
def refs():
    return {p.name:sha(p)for a,area in DOM.items()for split in ('dev','stream')for p in [part(area,split,'y')]}
def private(p):
    y={};g={};tag={}
    for a,area in DOM.items():
        for split in ('stream','dev'):
            q=read(part(area,split,'y'))
            for u,z in q.items():
                t=a+u
                if t not in p['work']:continue
                assert valid(p['work'][t],z['edges'])
                y[t]=signature(z['edges']);g[t]=a+'/'+z['group'];tag[t]=split
    assert set(y)==set(p['work'])
    assert set(g[u]for u in p['dev']).isdisjoint(g[u]for u in p['train']+p['probe'])
    for u,x in p['accepted'].items():assert y[u]==x and tag[u]=='stream'
    for u,(x,b)in p['feedback'].items():assert int(x==y[u])==b and tag[u]=='stream'
    assert all(tag[u]=='dev'for u in p['dev'])
    return y,g
def align(p,body,old):
    r=choose(p,body)
    assert set(old)==set(r)
    for key,row in r.items():
        a=old[key]
        assert a['keys']==row['keys']and a['choices']==row['choices']
        assert set(a['fits'])==set(row['fits'])
        for h,k in row['fits'].items():
            if 'w'in k:assert np.allclose(k['w'],a['fits'][h]['w'],atol=1.e-5)
            else:assert k==a['fits'][h]
def run(s,k):
    k=int(k);p=load();a=checked(s,k);body=a['body'];z=read(dest(s,k))
    assert z['sources']==sources(s,k)
    align(p,body,z['panels'])
    print('reproduced',s,k,flush=True)
    ids=p['probe']+p['dev'];n=len(p['probe']);ii=np.arange(len(ids))
    truth,G=private(p);t={};fx={};stats=[]
    for key,r in body.items():
        assert set(r)==set(ids)
        t[key]=np.array([int(r[u][0]==truth[u])for u in ids])
        fx[key]=t[key][n:]
    for h,l in z['panels'].items():
        v,g=h.split('_');b=prepare(p,body,v,g)
        y=np.stack([t[j]for j in l['keys']],axis=1)
        assert (y<=b.valid).all()
        checktruth(b.t,y[:n])
        charge=np.stack([np.array([body[j][u][1:]for u in ids])for j in l['keys']],1)
        sumc=y.sum(1);ok=y.max(1)
        f=dict(single=sumc/3,union=ok,duplicate=sumc-ok,valid=b.valid.sum(1),anyvalid=b.valid.any(1).astype(int),
                distinct=np.array([len(set(t)-{-1})for t in b.g[:,0]]),prompt=charge[:,:,0].sum(1),
                completion=charge[:,:,1].sum(1),cut=(1-charge[:,:,2]).sum(1))
        for alg,sel in l['choices'].items():f['chosen'if alg=='set'else alg]=y[ii,sel]
        f['miss']=ok-f['chosen']
        assert (f['miss']>=0).all()
        fx.update({h+'_'+a:x[n:]for a,x in f.items()})
        for area in ('h','m','both'):
            take=np.array([u[0]==area or area=='both'for u in ids[n:]])
            row=dict(s=s,k=k,train=v,calls=g,area=area,n=int(take.sum()),**{h:float(x[n:][take].mean())for h,x in f.items()})
            if g in ('DMX','MCE')and area=='both':
                print('workflow',s,k,v,g,*[round(row[m]*100,2)for m in ('single','union','chosen','vote','anyvalid')],flush=True)
            stats.append(row)
    d=folder(s,k);d.mkdir()
    csvfile(d/'cases.csv',[dict(uid=u,group=G[u],**{name:y[j]for name,y in fx.items()})for j,u in enumerate(ids[n:])])
    csvfile(d/'summary.csv',stats)
    print('frozen',s,k,write(d/'complete.json',dict(decisions=sha(dest(s,k)),oracle=refs(),
        source={v:sha(ROOT/'src'/(v+'.py'))for v in ('score420','refreshscore','rule420','querystats')},
        output={p.name:sha(p)for p in d.glob('*.csv')})))
if __name__=='__main__':run(*sys.argv[1:])
