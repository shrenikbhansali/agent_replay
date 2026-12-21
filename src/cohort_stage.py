"""Reconstruct every physical request for the three-checkpoint study.

Does not import model code. Stages are separate Slurm submissions. The first
uses Y worker receipts, second adds X results, last uses the remaining calls.
"""
from cohort import *
from cohort_schedule import key
import stats_io as io
from datetime import datetime,timezone


def replay(file,size,i,pred,y):
    lines=file.read_text().splitlines()
    assert len(lines)%2==0
    rows=permutation(size,i)
    pointer=0;left=N;prev=''
    for wave in range(len(lines)//2):
        q,reply=lines[2*wave:2*wave+2]
        assert left>0
        n=min(N-pointer,max(1,left//3))
        ids=rows[pointer:pointer+n]
        assert json.loads(q)==dict(mode='ask',panel=i,size=size,seen=pointer,left=left,wave=wave,n=n,
                                     ids=vecsha(ids),prev=prev)
        z=pred[pointer:pointer+n]
        assert len(z)==n
        prev=hashlib.sha256((q+vecsha(z)).encode()).hexdigest()
        assert json.loads(reply)==dict(wave=wave,hash=prev,grades=vecsha(z))
        err=int(np.count_nonzero(z!=y[ids]))
        pointer+=n
        if n+2*err>left:
            assert wave==len(lines)//2-1 and n==1
            left-=1
        else:left-=n+2*err
    assert pointer==len(pred)
    return left,len(lines)//2


def results(size,stage,side,part,ref,receipts,compute,bits,logits,y):
    p,info=one(f'{stage}_{size}_{side}_{part}')
    r=info['request']
    assert r==ref
    assert info['name']==names(size)[side]
    assert load(p/'args.json')==dict(stage=stage,size=size,side=side,part=part,signature=ref)
    assert info['flips']==0 and info['max_error']<1e-4
    checks=load(p/'hashes.json')
    assert all(checks[f]==h for f,h in load(path(size)/'launch.json')['code'].items())
    z=restore(p/'pred.npz')
    ix=z['idx']
    assert len(ix)==len(np.unique(ix))==info['n']
    assert np.array_equal(z['pred'],np.argmax(z['logits'],axis=1))
    assert (bits[side,ix]==-1).all()
    bits[side,ix]=(z['pred']!=y[ix]).astype(np.int8)
    logits[side,ix]=z['logits']
    receipts[p.name]=asset(p)
    compute.append({**{k:v for k,v in info.items() if k not in ('files','decision')},'run':p.name})
    return p,z,info


def save_request(size,name,arrays,folder,receipts,**extra):
    filename='request.npz' if name=='request' else 'verify.npz'
    stampfile=folder/(name+'.json')
    assert not stampfile.exists()
    with (folder/filename).open('xb') as f:np.savez(f,**arrays)
    msg=dict(size=size,launch=digest(folder/'launch.json'),cpu=digest(__file__),receipts=receipts,
             count={k:len(a) for k,a in arrays.items() if k.count('_')==1},
             file=digest(folder/filename),**extra)
    print('saved',name,msg['count'],stamp(stampfile,msg))


def previous(size,name,folder,receipts):
    filename='request.npz' if name=='request' else 'verify.npz'
    p=folder/(name+'.json')
    info=load(p)
    assert info['size']==size and info['launch']==digest(folder/'launch.json')
    assert info['cpu']==digest(__file__) and info['receipts']==receipts
    return digest(p),restore(folder/filename,info['file'])


def run(size,target):
    protocol()
    folder=path(size)
    start=folder/'launch.json'
    init=load(start)
    y=key()
    bits=np.full((3,len(y)),-1,np.int8)
    logits=np.full((3,len(y),2),np.nan,np.float32)
    compute=[];receipts={};orders=[];panels=[];asks=[]
    for i in range(PANELS):
        p,z,info=results(size,'screen',0,i,digest(start),receipts,compute,bits,logits,y)
        k0=info['decision']
        order=permutation(size,i)
        assert vecsha(order)==init['orders'][i]
        assert np.array_equal(z['idx'],order[:len(z['idx'])])
        left,waves=replay(p/'waves.jsonl',size,i,z['pred'],y)
        used=z['idx']
        # Admission is exactly the longest prefix within cap, even if the last
        # positive cannot be certified. Verify without access to any later grade.
        cumulative=np.cumsum(1+2*bits[0,used].astype(np.int64))
        k=int(np.searchsorted(cumulative,N,side='right'))
        verify=used[:k][bits[0,used[:k]]==1]
        c=len(verify)
        reject=len(used)-k
        assert k>=N//3 and reject in (0,1)
        assert len(used)+2*c+left==N and (left==0 or reject==1)
        assert k0==dict(k=k,Y=len(used),C=c,waves=waves,calls=N-left,left=left,reject=reject)
        asks.append(verify)
        panels.append(dict(panel=i,size=size,n=N,**k0))
        orders.append(order)
    ask=np.concatenate(asks)
    assert len(ask)==len(np.unique(ask)) and len(ask)>0
    request={f's{j}_-1':ask for j in (1,2)}
    if target=='request':
        io.write(f'cohort/screen_{size}.csv',panels)
        save_request(size,'request',request,folder,receipts,panels=panels)
        return
    ref,expected=previous(size,'request',folder,receipts)
    assert load(folder/'request.json')['panels']==panels
    for side in (1,2):
        p,z,info=results(size,'review',side,-1,ref,receipts,compute,bits,logits,y)
        assert np.array_equal(z['idx'],ask) and np.array_equal(expected[f's{side}_-1'],ask)
    physical=[]
    for i,r in enumerate(panels):
        ix=asks[i]
        assert ((bits[1:,ix]>=0)&(bits[1:,ix]<=1)).all()
        totals=(1-bits[1:,ix]).sum(axis=1)
        physical.append(dict(**r,f1=int(totals[0]),f2=int(totals[1]),
                             t1=float(totals[0]/r['k']),t2=float(totals[1]/r['k'])))
    assert sum(d['calls'] for d in physical)==sum(c['n'] for c in compute)
    verify={}
    for side in range(3):
        for i in ([-1] if side==0 else range(PANELS)):
            prefix=f's{side}_{i}'
            frame=base(i) if i>=0 else np.arange(PANELS*N)
            verify[prefix]=frame[bits[side,frame]<0]
            ctrl=frame[bits[side,frame]>=0][:64]
            if not len(ctrl):ctrl=np.flatnonzero(bits[side]>=0)[:64]
            assert len(ctrl)>0 and np.isfinite(logits[side,ctrl]).all()
            verify[prefix+'_ctrl']=ctrl
            verify[prefix+'_expected']=logits[side,ctrl]
    if target=='commit':
        out=folder/'estimates.csv'
        assert not out.exists()
        import csv
        with out.open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(physical[0]))
            w.writeheader();w.writerows(physical)
        save_request(size,'commit',verify,folder,receipts,request=ref,estimates=digest(out),panels=physical)
        return
    assert target=='validation'
    commit=load(folder/'commit.json')
    assert commit['panels']==physical and commit['request']==ref and commit['estimates']==digest(folder/'estimates.csv')
    ref,expected=previous(size,'commit',folder,receipts)
    for k,v in verify.items():
        assert np.array_equal(expected[k],v)
        if k.count('_')!=1 or len(v)==0:continue
        side,i=map(int,k[1:].split('_'))
        p,z,info=results(size,'validation',side,i,ref,receipts,compute,bits,logits,y)
        assert np.array_equal(z['idx'],v)
    assert bits.min()>=0 and np.isfinite(logits).all()
    assert sum(r['n'] for r in compute)==N*PANELS*3
    rows=[]
    for i,r in enumerate(physical):
        order=orders[i];ix=base(i)
        a,b=verify_order(bits[0],order)
        assert a==r['k'] and b==r['Y']
        counts=np.bincount(4*bits[1,ix]+2*bits[2,ix]+bits[0,ix],minlength=8)
        all1=(bits[1]==0)&(bits[0]==1)
        all2=(bits[2]==0)&(bits[0]==1)
        for j,x in enumerate([all1,all2],1):
            assert int(x[order[:a]].sum())==r['f'+str(j)]
            assert abs(float(x[order[:a]].mean())-r['t'+str(j)])<1e-15
        d=dict(**r,**{f'n{j:03b}':int(v) for j,v in enumerate(counts)},
               m=int(bits[0,ix].sum()),m1=int(bits[1,ix].sum()),m2=int(bits[2,ix].sum()),
               T1=int(all1[ix].sum()),T2=int(all2[ix].sum()),
               U1=int(((bits[0,ix]==0)&(bits[1,ix]==1)).sum()),
               U2=int(((bits[0,ix]==0)&(bits[2,ix]==1)).sum()))
        assert d['T1']==counts[1]+counts[3] and d['T2']==counts[1]+counts[5]
        assert d['T1']-d['U1']==d['m']-d['m1'] and d['T2']-d['U2']==d['m']-d['m2']
        rows.append(d)
    print('verified',size,len(rows),'panels','calls',sum(r['calls'] for r in rows))
    print('estimates',np.mean([[r['t1'],r['t2']] for r in rows],axis=0))
    print('actual',np.mean([[r['T1'],r['T2']] for r in rows],axis=0)/N)
    output=folder/'all.npz'
    with output.open('xb') as f:np.savez(f,bits=bits,logits=logits)
    io.write(f'cohort/cases_{size}.csv',rows)
    io.write(f'cohort/compute_{size}.csv',compute)
    print(stamp(folder/'valid.json',dict(size=size,commit=ref,receipts=receipts,file=digest(output),
                          cpu=digest(__file__),cases=digest(io.RES/'cohort'/f'cases_{size}.csv'),
                          compute=digest(io.RES/'cohort'/f'compute_{size}.csv'))))


if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])
