"""Join locked policy choices and private counterfactual ALFWorld dispatches after all verification."""
import agent_signals
from seal478 import OUT,ROOT,load,locked,pars,LETTERS,SEEDS,MODES,sha,read,write,Path,os,sys
from board478 import OPS,ghash,catalogue
from dispatch477 import D,SECRET,sources,selected
from querystats import dump,csvfile
import itertools,json,numpy as np,collections
def tape(jobs,doc):
    assert len(jobs)==len(set(jobs))==10
    records={};proof=[];q,_,_=catalogue()
    for i,j in enumerate(jobs):
        pub=D/(j+'.json');private=SECRET/(j+'.json')
        z=read(pub);assert z['job']==j and z['digest']==sha(private)
        p=read(private)
        assert p['sources']==sources() and (p['i'],p['n'],p['part'])==(i,len(jobs),'dev')
        assert p['ids']==selected(q,'dev',i,len(jobs))
        assert set(p['ids'])==set(p['choices'])and z['runs']==len(p['ids'])*7
        assert not (set(records)&set(p['ids']))
        for x in p['choices'].values():
            assert x['key']in OPS and set(x['result'])==set(OPS)
            for v in x['result'].values():assert v[0]in (0,1)and 0<=v[1]<=10 and bool(v[0])==(v[2]=='win')
        records.update(p['choices']);proof.append(dict(job=j,source=sha(pub),runs=z['runs'],wall=z['wall']))
    assert set(records)==set(doc['tasks']) and len({r['group']for r in records.values()})==22
    return records,proof
def basemetrics(doc,rec):
    tasks=list(doc['tasks'])
    oracle=np.array([OPS.index(rec[u]['key'])for u in tasks])
    success=np.array([[rec[u]['result'][v][0]for v in OPS]for u in tasks],float)
    commands=np.array([[rec[u]['result'][v][1]for v in OPS]for u in tasks],float)
    rooms=np.array([rec[u]['group']for u in tasks])
    novel=np.array([doc['tasks'][u]['novel']for u in tasks],bool)
    fresh=np.array([doc['tasks'][u]['unseen']for u in tasks],bool)
    assert (fresh<=novel).all()
    maps=np.array([[[LETTERS.index(y)for y in m]for m in doc['tasks'][u]['maps']]for u in tasks])
    order=np.array([doc['tasks'][u]['order']for u in tasks])
    return tasks,oracle,success,commands,rooms,novel,fresh,maps,order
def run_metrics(doc,rec,lock,arms):
    U,Y,S,C,room,novel,fresh,R,order=basemetrics(doc,rec)
    K=lock['keys'];T=lock['costs'];n=len(U);I=np.arange(n)
    assert R.shape==(n,6,6)and set(K)==set(T)==set(U)
    assert np.all(np.sort(R,1)==np.arange(6)[None,:,None])
    assert np.all(np.sort(R,2)==np.arange(6)[None,None,:])
    # R[task,installation,semantic operation] is the local key.
    # bind[task,installation,key] recovers the executed procedure.
    bind=np.argsort(R,axis=-1)
    baseline=dict(script=S[I,Y],script_calls=C[I,Y],always_random=S.mean(1),oracle=S.max(1),
        multiple=(S.sum(1)>1).astype(float),any=(S.sum(1)>0).astype(float))
    runs={}
    for a in arms:
        via={}
        def choose(t):return np.array([K[u][a][t]for u in U])
        def cost(t):return np.array([T[u][t]for u in U])
        def measure(name,L,tok):
            # if only one installation is queried, use a singleton last axis
            if L.ndim==1:L=L[:,None]
            assert L.shape[0]==n and L.min()>=0 and L.max()<6
            hit=L==Y[:,None]
            success=S[I[:,None],L]
            count=C[I[:,None],L]
            via[name]=dict(native=success.mean(1),key=hit.mean(1),commands=count.mean(1),
                all_native=success.min(1),all_key=hit.min(1).astype(float),inp=tok,
                repeat=np.mean([L[:,i]==L[:,j]for i,j in itertools.combinations(range(6),2)],0)if L.shape[1]==6 else np.ones(n))
        for key in 'DM':measure(key,choose(key),cost(key))
        def activate(keys):return np.take_along_axis(bind,keys[:,:,None],axis=2)[:,:,0]
        for fixed in 'DM':
            intent=choose(fixed)
            keyids=R[I,:,intent]
            compiled=activate(keyids)
            assert np.all(compiled==intent[:,None])
            measure('binder'+fixed,compiled,cost(fixed))
        measure('zero',activate(np.repeat(choose('D')[:,None],6,axis=1)),cost('D'))
        assert np.allclose(via['zero']['native'],S.mean(1))and np.allclose(via['zero']['key'],1/6)
        for depth in [1,3,6]:
            codes=[str(depth)+str(j)for j in range(6)]
            keys=np.stack([choose(t)for t in codes],axis=1)
            calls=activate(keys)
            measure(str(depth),calls,np.stack([cost(t)for t in codes]).mean(0))
            via[str(depth)]['shown']=np.any(calls[:,:,None]==order[:,None,:depth],axis=2).mean(1)
            # For a partial binding, missing key identity is solved by drawing uniformly
            # from the unmatched keys. Average exactly over the possible fallbacks.
            known=order[:,:depth];wanted=choose('D')
            seen=(wanted[:,None]==known).any(1)
            mass=np.eye(6)[wanted]
            if depth<6:
                left=np.ones((n,6));left[I[:,None],known]=0
                mass=np.where(seen[:,None],mass,left/(6-depth))
            assert np.allclose(mass.sum(1),1)
            via['lookup'+str(depth)]=dict(native=(mass*S).sum(1),commands=(mass*C).sum(1),key=mass[I,Y],
                                              inp=cost('D'),known=seen.astype(float))
        assert np.allclose(via['lookup6']['native'],via['D']['native'])
        via['six_effect']=dict(native=via['6']['native']-via['M']['native'],key=via['6']['key']-via['M']['key'])
        runs[a]={v+'_'+k:z for v,t in via.items()for k,z in t.items()}
    return runs,baseline,room,novel,fresh,Y
def output(d,runs,base,room,novel,fresh,Y):
    data={**base};group={};per=[];perop=[];byroom=[]
    sets=dict(all=np.ones(len(room),bool),novel=novel,unseen=fresh,used=~novel)
    for v in 'B'+MODES:
        block=[r for k,r in runs.items()if k.startswith(v)]
        group[v]={s:np.stack([r[s]for r in block]).mean(0)for s in block[0]}
        data.update({v+'_'+s:t for s,t in group[v].items()})
        for j,op in enumerate(OPS):
            ix=Y==j
            if ix.any():perop.append(dict(actor=v,macro=op,n=int(ix.sum()),**{k:x[ix].mean()for k,x in group[v].items()}))
        for j in sorted(set(room)):
            ix=room==j
            byroom.append(dict(actor=v,room=j,n=int(ix.sum()),**{k:x[ix].mean()for k,x in group[v].items()}))
    for a,b in ('PU','PM','MD','PD','PB','UM','UD','DB'):
        for k in group[a]:
            if k.endswith(('_native','_key','_commands','_repeat')):data[a+'-'+b+'_'+k]=group[a][k]-group[b][k]
    for a in group:
        s=group[a]
        for t in ['native','key','commands']:
            x=s['6_'+t]
            for v in ['1','3','zero','binderD','binderM']:
                data[a+'_6-vs-'+v+'_'+t]=x-s[v+'_'+t]
            if t=='native':
                data[a+'_6-vs-script']=x-base['script']
                data[a+'_6-vs-D_binderM']=x-group['D']['binderM_native']
    for label,ix in sets.items():
        for actor,q in runs.items():
            per.append(dict(panel=label,actor=actor,n=int(ix.sum()),**{k:v[ix].mean()for k,v in q.items()}))
        saved=dump(d,label,room,ix,data)
        if label=='all':
            for v in 'BDMUP':
                print(v,*(f'{key} {100*saved[v+"_"+key]["mean"]:.2f}'for key in ('D_native','M_native','6_native','6_key','6_all_native')))
    csvfile(d/'draw.csv',per);csvfile(d/'macro.csv',perop);csvfile(d/'room.csv',byroom)
def run(stage,jobs):
    os.umask(0o077)
    d=OUT/stage;doc=load();z=locked(stage)
    assert not (d/'graded.json').exists()
    rec,proof=tape(jobs,doc)
    results=run_metrics(doc,rec,z,pars(stage))
    output(d,*results)
    print('graded',write(d/'graded.json',dict(source=sha(Path(__file__)),policy=sha(d/'seal.json'),
        note=sha(ROOT/'notes/478_cost.md'),executions=proof,files={p.name:sha(p)for p in sorted(d.glob('*.csv'))})))
def test():
    import tempfile
    doc=load();q=doc['tasks'];a=pars('one')
    # Artificial data, never consult native rollouts.
    sim={u:dict(key=OPS[i%6],group=str(i%22),result={k:[int(i%6==j),4]for j,k in enumerate(OPS)})for i,u in enumerate(q)}
    keys={};costs={}
    for i,(u,r)in enumerate(q.items()):
        y=i%6
        row=dict(D=y,M=y)
        for d in [1,3,6]:
            for j,p in enumerate(r['maps']):row[str(d)+str(j)]=LETTERS.index(p[y])
        keys[u]={v:row for v in a};costs[u]={k:100 for k in row}
    params=run_metrics(doc,sim,dict(keys=keys,costs=costs),a)
    assert all(np.all(x['6_native']==1)and np.all(x['zero_key']==1/6)for x in params[0].values())
    assert all(np.all(x['6_shown']==1)for x in params[0].values())
    with tempfile.TemporaryDirectory()as tmp:output(Path(tmp),*params)
    print('passed binder and dispatch fixtures')
if __name__=='__main__':
    if sys.argv[1]=='test':test()
    else:run(sys.argv[1],sys.argv[2:])
