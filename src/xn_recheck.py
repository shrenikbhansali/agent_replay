"""Study 113. A fresh, non-overlapping set of literal permutations for 107."""
import sys,time,math
import numpy as np
import stats_io as io
import xn,xn_replay as replay

R=65536
SEED=113117
KEYS=['t1','t2','t1-t2','m','fr_government_01']


def run(sid):
    bits=replay.certified()['bit'+str(sid)]
    src=io.RES/'audit/xnli_replay.csv'
    old={(p['method'],p['query']):p for p in io.csv_rows(src) if int(p['sid'])==sid}
    bits0=bits[0]
    first=xn.inputs(sid%2)
    cell=(first['lang']==xn.LANGS.index('fr'))&(first['genre']==xn.GENRES.index('government'))&bits[1]&~bits[2]
    code=(~bits[1]).astype(int)+2*(~bits[2])+4*cell
    def values(idx):
        a=np.bincount(code[idx],minlength=8)
        one=a[1]+a[3];two=a[2]+a[3]+a[6]
        assert a[4]==a[5]==a[7]==0
        return np.array([one,two,one-two,len(idx),a[6]],float)
    truth=values(np.flatnonzero(bits0))
    assert truth.tolist()==[int(old[replay.METHODS[1],k]['truth']) for k in KEYS]
    start=time.monotonic()
    err=np.empty((7,R,len(KEYS)),float)
    for r in range(R):
        rng=np.random.default_rng([SEED,0,sid,r])
        perm=rng.permutation(xn.N)
        Y=bits0[perm]
        for adv in (0,1,2,3,5,6):
            idx,q,d,cost,waves=replay.simulate(adv,perm,np.random.default_rng([SEED,1,sid,r,adv]),Y)
            assert cost<=xn.N and waves<=xn.N
            err[adv,r,:]=values(idx)*float(q/max(1,len(idx)))-truth
            if adv==0:
                err[4,r,:]=err[adv,r,:]
                err[adv,r,:2]+=float(d)
        if (r+1)%4096==0:print(sid,r+1,round(time.monotonic()-start,2),flush=True)
    sq=err**2
    new=sq.mean(axis=1)
    se=sq.std(axis=1,ddof=1)/math.sqrt(R)
    rows=[]
    for i,m in enumerate(replay.METHODS):
        for j,k in enumerate(KEYS):
            prev=old[m,k]
            law=float(prev['law'])
            if law<1.e-10:assert np.max(sq[i,:,j])<1.e-8
            z=(new[i,j]-law)/se[i,j] if se[i,j]>1.e-12 else ''
            row=dict(**xn.identifier(sid),method=m,query=k,R=R,truth=int(truth[j]),
                   law=law,first=prev['empirical'],first_se=prev['se'],first_z=prev['z'],
                   second=new[i,j],se=se[i,j],z=z,bias=err[i,:,j].mean())
            rows.append(row)
    io.write(f'audit/check_{sid}.csv',rows)
    print('largest',max((abs(r['z']),r['method'],r['query']) for r in rows if r['z']!=''))


def collect():
    rows=sum([io.csv_rows(io.RES/f'audit/check_{i}.csv') for i in range(6)],[])
    assert len(rows)==6*7*5
    io.write('audit/xnli_check.csv',rows)
    valid=[(abs(float(r['z'])),r) for r in rows if r['z']!='']
    print('largest',max(valid,key=lambda v:v[0]),len(valid))
    print('above 3',sum(x>3 for x,_ in valid),'above 5',sum(x>5 for x,_ in valid))
    for _,r in valid:
        if (r['sid'],r['method'],r['query']) in [('2','quota','t1'),('5','mixed','fr_government_01')]:
            print('specified',r)


if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:run(int(sys.argv[1]))

