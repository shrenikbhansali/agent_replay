"""Offline scoring of immutable 461 grids. Production votes lock before any correctness checks."""
from seal461 import verify,frozen,read,load,GRIDS,CONDITIONS,SEEDS,enumerated,choices,sha,write
import numpy as np,sys,itertools,collections
from pathlib import Path
from querystats import dump,csvfile
from queryoracle import lookup,checks
from draftexec import finger

R=range(3)
pairs=list(itertools.combinations(R,2))

def unit(arms):
    # Integer numerator over 6 equiprobable assignments. Test IDs themselves, not aggregate scores.
    def mass(rows):
        assert 6%len(rows)==0
        return tuple(collections.Counter(row[j] for row in rows for _ in range(6//len(rows))) for j in R)
    def add(a,b):return tuple(x+y for x,y in zip(a,b))
    for (k,l), by in arms.items():
        for ab in by:
            assert mass(by[ab]['shared'])==mass(by[ab]['split'])
            for name,groups in by[ab].items():
                assert all(len(set(row))==3 for row in groups) # distinct route labels even if prompts match
        if k!=l:
            labelled=[add(mass(by[a][g]),mass(by[b][g]))for a,b in [('DD','MM'),('DM','MD')]for g in ('shared','split')]
            assert all(x==labelled[0]for x in labelled)
def layout(mask,cond,seeds=SEEDS):
    result={}
    for k,l in itertools.product(seeds,repeat=2):
        by={}
        for ab in ('DD','MM')if k==l else ('DD','MM','DM','MD'):
            z=by[ab]={}
            for name,rows in choices(cond).items():
                z[name]=[tuple(enumerated(ab[int(i>0)],(k,l,l)[i],mask+cond+str(row[i])+str(i))for i in R)for row in rows]
        result[k,l]=by
    unit(result)
    return result

def ids2(values,empty=None):
    lookup={empty:-1}
    return np.array([[lookup.setdefault(x,len(lookup)) for x in row] for row in values],np.int32)

def unpack(ids,keys,exe,gen):
    fp=ids2([[exe[u][k][1][0] if exe[u][k][1] else None for u in ids]for k in keys])
    bag=ids2([[exe[u][k][1][1] if exe[u][k][1] else None for u in ids]for k in keys])
    sql=ids2([[gen[k][u]['sql'] for u in ids]for k in keys])
    meta=np.array([[exe[u][k][0][0] for u in ids]for k in keys])
    empty=np.array([[exe[u][k][0][2]==0 for u in ids]for k in keys])
    zero=finger([(0,)])[0]
    count0=np.array([[bool(exe[u][k][1]) and exe[u][k][1][0]==zero for u in ids]for k in keys])
    assert np.array_equal(fp>=0,meta=='ok') and np.array_equal(fp>=0,bag>=0)
    other={name:np.array([[gen[k][u][name] for u in ids]for k in keys]) for name in ('top_masked','inp','out','eos')}
    return dict(fp=fp,bag=bag,sql=sql,status=meta,empty=empty,zero=count0,**other)

def vcalc(F):
    valid=F>=0
    count=((F[:,None]==F[None,:])&valid[:,None]).sum(1)
    return np.where(valid.any(0),count.argmax(0),-1)
def validate(arms,idx,fp,policies):
    done=set()
    for (k,l),by in arms.items():
        if k!=l:continue
        for ab,groups in by.items():
            for tag,rows in groups.items():
                for row in rows:
                    key=' '.join(row)
                    assert key not in done
                    assert np.array_equal(vcalc(fp[[idx[f] for f in row]]),policies[key])
                    done.add(key)
    return done
def cart(cell,kind):
    return cell['split'][kind]-cell['shared'][kind]
def clean(y):return np.where(abs(y)<1.e-11,0.,y)
def cell(X,Y,keys):
    F=X['fp'][keys];good=F>=0
    Z=Y[keys].astype(float)
    chosen=vcalc(F)
    p=np.where(chosen<0,0,Z[chosen,np.arange(len(chosen))])
    hit=Z.max(0);acc=Z.mean(0)
    extra=Z.sum(0)-hit
    bad=good&(Z==0)
    pair=np.stack([Z[i]*Z[j] for i,j in pairs]).sum(0)
    triple=Z.prod(0)
    assert np.allclose(hit,Z.sum(0)-pair+triple)and np.all(p<=hit)
    assert np.allclose(3*acc-extra-(hit-p),p)
    def same(x,mask):
        return np.stack([(x[i]==x[j])&mask[i]&mask[j]for i,j in pairs]).mean(0)
    seen0=good[0]
    seen1=good[1]&(F[1]!=F[0])
    seen2=good[2]&(F[2]!=F[0])&(F[2]!=F[1])
    return dict(A=acc,C=hit,S=p,D=extra,L=hit-p,any=good.any(0),all=good.all(0),nvalid=good.sum(0),
      correct_pairs=pair,triple=triple,second=Z[1]*(1-Z[0]),third=Z[2]*(1-Z[1])*(1-Z[0]),
      distinct=seen0*1.+seen1+seen2,same_sql=same(X['sql'][keys],X['sql'][keys]>=0),
      same_fp=same(F,good),same_bad=same(F,bad),same_bad_bag=same(X['bag'][keys],bad),
      same_bad_nontrivial=same(F,bad&~X['empty'][keys]&~X['zero'][keys]),
      same_bad_all=(bad.all(0)&(F[0]==F[1])&(F[1]==F[2])),
      empty_hit=(X['empty'][keys]&Z.astype(bool)).any(0),zero_hit=(X['zero'][keys]&Z.astype(bool)).any(0),
      masked=X['top_masked'][keys].sum(0),tokens=(X['inp'][keys]+X['out'][keys]).sum(0),
      first=Z[0],tail=Z[1:].max(0))
def mean(d):
    return {k:np.stack([v[k] for v in d]).mean(0) for k in d[0]}
def diff(d,e):
    return {k:clean(v-e[k])for k,v in d.items()}
def analyze(arms,X,Y,idx):
    rows=collections.defaultdict(list)
    seed={}
    def stash(tag,e):
        for key,x in e.items():rows[tag+'_'+key].append(x)
    for (k,l),by in arms.items():
        Z={};pool=[];possible=[]
        for ab,groups in by.items():
            z=Z[ab]={}
            for tag,rs in groups.items():
                c=[cell(X,Y,[idx[f]for f in row]) for row in rs]
                pool.extend([q['all'] for q in c]);possible.extend([q['any']for q in c])
                z[tag]=mean(c)
            z['gap']=diff(z['split'],z['shared'])
            for key in ('A','nvalid','tokens','first','masked'):assert not np.any(z['gap'][key])
            assert np.allclose(z['gap']['C'],-z['gap']['D'])
        block='one' if k==l else 'two'
        valid=np.stack(pool).min(0).astype(float)
        can=np.stack(possible).min(0).astype(float)
        stash(block,dict(valid=valid,possible=can))
        if k==l:
            for a in ('D','M'):
                for tag,e in Z[a+a].items():stash(a+'_'+tag,e)
            effect=diff(Z['MM']['gap'],Z['DD']['gap'])
            seed[k]=effect
            label='I'
        else:
            mixed={}
            for t in ('shared','split'):
                same=mean([Z['DD'][t],Z['MM'][t]])
                crossed=mean([Z['DM'][t],Z['MD'][t]])
                mixed[t]=diff(crossed,same)
                for key in ('A','nvalid','tokens','first','masked'):assert not np.any(mixed[t][key])
                # Independently recover the crossed effect from correctness of singleton and pair.
                rows_now=by['DD'][t]
                alt=by['MM'][t]
                proof=[]
                for r,s in zip(rows_now,alt):
                    u,v=([Y[idx[j]].astype(float) for j in q]for q in (r,s))
                    proof.append(.5*(u[0]-v[0])*(np.maximum(*u[1:])-np.maximum(*v[1:])))
                assert np.allclose(mixed[t]['C'],np.mean(proof,axis=0))
                for tag,e in [('same',same),('mix',crossed),('mixing',mixed[t])]:stash(tag+'_'+t,e)
            label='J'
            effect=diff(mixed['split'],mixed['shared'])
        stash(label,effect)
        for key in ('C','S','same_bad','same_bad_nontrivial'):
            stash(label+'_valid',{key:valid*effect[key]})
            stash(label+'_possible',{key:can*effect[key]})
    return {k:clean(np.mean(x,axis=0)) for k,x in rows.items()},seed
def run(stage):
    doc=load();ids=doc['ids']
    db=np.array([doc['selected'][u]['db']for u in ids])
    lock=verify(stage);dst=frozen(stage).parent
    assert not (dst/'graded.json').exists()
    exe,gen,pol=[read(dst/(s+'.json'))for s in ('execution','generated','policies')]
    keys=sorted(gen);idx={k:j for j,k in enumerate(keys)}
    X=unpack(ids,keys,exe,gen)
    design={(m,g):layout(m,g)for m,g in itertools.product(GRIDS,CONDITIONS)}
    checked=set.union(*(validate(a,idx,X['fp'],pol)for a in design.values()))
    assert checked==set(pol)
    print('locked votes validated',len(checked)*len(ids),flush=True)
    # First access to reference outcomes in this process after the public replay.
    truth,_=lookup('7',4)
    Y=np.array([[int(truth[u]is not None and (z:=exe[u][k][1])is not None and z[truth[u][0]]==truth[u][1])for u in ids]for k in keys],np.int8)
    assert np.all(Y<=(X['fp']>=0))
    np.savez_compressed(dst/'cases.npz',ids=ids,db=db,keys=keys,Y=Y,**X)
    out=[];cmp=[];FX={};seeded=[];mask=np.ones(len(ids),bool)
    for (m,g),a in design.items():
        tag=m+g
        fx,seeds=analyze(a,X,Y,idx)
        FX[tag]=fx
        for k,e in seeds.items():seeded.append(dict(grid=tag,k=k,**{z:v.mean()for z,v in e.items()}))
        for v in 'DM':
            sub=[i for i,key in enumerate(keys)if key.startswith(v)and key.split('_')[1].startswith(tag)]
            assert len(sub)==27
            items=X['status'][sub]
            stat={t:int((items==t).sum())for t in sorted(set(X['status'].ravel()))}
            out.append(dict(grid=tag,v=v,n=items.size,correct=Y[sub].mean(),valid=(items=='ok').mean(),empty=X['empty'][sub].mean(),
                zero=X['zero'][sub].mean(),masked=(X['top_masked'][sub]>0).mean(),truncated=1-np.mean(X['eos'][sub]),**stat))
        rep=dump(dst,tag,db,mask,fx)
        print(tag,'pp',[(t,[round(rep[t][q]*100,3)for q in ('mean','low','high')])for t in ('D_gap_C','M_gap_C','I_C','I_S','J_C','I_any','I_same_bad')],flush=True)
    for m,g in itertools.product(GRIDS,CONDITIONS):
        for v in 'DM':
            if g=='N':
                src=[idx[enumerated(v,k,m+'N0'+str(j))]for k in SEEDS for j in R]
                tgt=[idx[enumerated(v,k,m+'P0'+str(j))]for k in SEEDS for j in R]
            else:
                src=[idx[enumerated(v,k,m+g+'0'+str(j))]for k in SEEDS for j in R]
                tgt=[idx[enumerated(v,k,m+g+'1'+str(j))]for k in SEEDS for j in R]
            cmp.append(dict(m=m,g=g,v=v,n=len(src)*len(ids),**{q:float(np.mean(z[src]==z[tgt]))for q,z in dict(Y=Y,**X).items()}))
    fx={}
    for a,b in [('CN','ON'),('CL','OL'),('CP','OP'),('CN','CL'),('CN','CP'),('ON','OL'),('ON','OP')]:
        for key in ('I_C','I_S','I_any','I_same_bad','I_same_bad_nontrivial','J_C','J_S','D_gap_C','M_gap_C','D_gap_S','M_gap_S','D_shared_nvalid','M_shared_nvalid','D_shared_A','M_shared_A'):
            fx[f'{a}-{b}_{key}']=clean(FX[a][key]-FX[b][key])
    dump(dst,'contrasts',db,mask,fx)
    for tag,rows in [('status',out),('check',cmp),('seeds',seeded)]:csvfile(dst/(tag+'.csv'),rows)
    files={p.name:sha(p)for p in [dst/'cases.npz',*dst.glob('*.csv')]}
    print('done',write(dst/'graded.json',dict(files=files,program=sha(Path(__file__)),truth=checks('7',4),seal=sha(frozen(stage)),missing=sum(truth[u]is None for u in ids))))
if __name__=='__main__':run(sys.argv[1])

