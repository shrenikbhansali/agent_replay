"""304 | Disentangle the deployed agent by replacing whole components across verified histories."""
from port_grade import (SimpleNamespace,State,label,completed,verify,sha,read,ingredients,files,verify_asset,OUT,boards,pack,unpack,
             AREACODES,rulebook,squash,references,correct,predict,save)
from swap_summary import clusters
import itertools,numpy as np,sys,csv,time,argparse
def config(size,area,rule):
    p,_,tag=rule.partition('-')
    return SimpleNamespace(size=size,area=area,policy=p,cost='normal',acquire='full',seed=299,tag=tag or 'a')
def load(b0,bs,book,dev):
    name=label(b0);directory=completed(name)
    a=SimpleNamespace(**read(directory/'args.json'))
    assert label(a)==name
    meta=read(directory/'done.json')
    chk=verify(directory,['lmcore.py']+[p.name for p in ingredients()if p.suffix=='.py'])
    assert all(sha(p)==chk[p.name]for p in ingredients())
    assert meta['name']==name and {p.name:sha(p)for p in files(a)}==meta['files']
    tab=OUT/f'eval_{name}_report.csv'
    report=next(csv.DictReader(tab.open()))
    assert directory.name.endswith('_'+report['job'])
    D=verify_asset(directory,meta['stages'][3],'stage3.json')
    state=State.load(directory,3,D['public'])
    d=verify_asset(directory,meta['dev'],'dev.npy',np.load)
    v=unpack(dev,dev,d)
    u,width=state.emit(bs,book,dev)
    w={k:book[k].emit(state.plan.program)for k in dev}
    r={k:u[k]-w[k]for k in dev}
    t={k:width[k]*squash(v[k],D['cal'],1.)for k in dev}
    assert all(np.all(z==.2)for z in width.values())
    y=verify_asset(directory,meta['deployed'],'deployment.npy',np.load)
    assert np.allclose(pack(dev,dev,{k:w[k]+r[k]+t[k]for k in dev}),y,atol=1.e-10,rtol=1.e-10)
    check={key:{}for key in ['full','bounded','model','rules','cheap','portable','model_memory']}
    with (OUT/f'eval_{name}_cases.csv').open()as f:
        for row in csv.DictReader(f):
            key=row['agent']
            if key in check:check[key][row['uid']]=int(row['joint'])
    assert all(len(x)==len(dev)for x in check.values())
    ref={k:np.array([table[str(j)]for j in dev])for k,table in check.items()}
    return (t,w,r),ref,v
def run(size,a,policy,baselines,tag):
    tic=time.monotonic()
    area=AREACODES[a];dev=boards(area,'dev');bs={**boards(area,'stream'),**dev}
    book={u:rulebook(b,area)for u,b in dev.items()}
    arms=[policy]+baselines
    assert len(set(arms))==len(arms)
    A={p:load(config(size,a,p),bs,book,dev)for p in arms}
    ref=references(area,'dev',dev)
    g=np.array([ref[k]['group']for k in dev])
    slots=['model','rules','memory']
    def assess(vals):
        return np.array([correct(predict(b,sum(x[k]for x in vals)),ref[k])for k,b in dev.items()],float)
    for key,(x,t,v)in A.items():
        for agent,vals in dict(full=x,bounded=x[:1],model=[v],rules=[x[1]],cheap=x[1:],portable=x[:2],model_memory=x[::2]).items():
            score=assess(vals)
            assert np.array_equal(t[agent],score),(key,agent,np.sum(t[agent]!=score))
    print('reproduced',size,a,len(arms),len(dev),flush=True)
    cases=[];table=[]
    for base in baselines:
        b=A[base];f=A[policy]
        fixed=dict(size=size,area=a,policy=policy,baseline=base)
        scores={}
        for r in itertools.product('01',repeat=3):
            chosen=[(b if flag=='0'else f)[0][k]for k,flag in enumerate(r)]
            arr=assess(chosen);scores[''.join(r)]=arr
        s={**scores}
        for j,key in enumerate(slots):
            at=[]
            for order in itertools.permutations(range(3)):
                k=order.index(j)
                src=''.join(str(int(i in order[:k]))for i in range(3))
                dst=''.join(str(int(i in order[:k+1]))for i in range(3))
                at.append(scores[dst]-scores[src])
            s['share_'+key]=np.mean(at,axis=0)
            s['only_'+key]=scores['0'*j+'1'+'0'*(2-j)]-scores['000']
            s['last_'+key]=scores['111']-scores['1'*j+'0'+'1'*(2-j)]
        s['total']=s['111']-s['000']
        s['raw']=f[1]['model']-b[1]['model']
        s['nomem']=f[1]['portable']-b[1]['portable']
        s['external']=f[1]['cheap']-b[1]['cheap']
        s['gain_base']=s['011']-s['000']
        s['gain_learned']=s['111']-s['100']
        s['interaction']=s['gain_learned']-s['gain_base']
        assert np.allclose(sum(s['share_'+k]for k in slots),s['total'])
        known=list(s)
        arr=np.stack([s[k]for k in known],axis=1)
        est=clusters(g,arr,seed=304)
        for i,k in enumerate(known):table.append(dict(**fixed,contrast=k,**est[i]))
        for i,u in enumerate(dev):cases.append(dict(**fixed,uid=u,toolset=g[i],**{k:x[i]for k,x in s.items()}))
        print(size,a,policy,base,*[round(100*s[k].mean(),2)for k in
            ['000','100','011','111','total','share_model','share_rules','share_memory','raw','nomem','interaction']],
            round(time.monotonic()-tic,2),flush=True)
    name=f'cross304_{size}_{a}_{policy}_{tag}'
    save(OUT/(name+'_summary.csv'),table);save(OUT/(name+'_cases.csv'),cases)
    print('validated',name,len(cases),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('size');p.add_argument('area');p.add_argument('policy');p.add_argument('tag')
    p.add_argument('baselines',nargs='+')
    q=p.parse_args()
    run(q.size,q.area,q.policy,q.baselines,q.tag)

