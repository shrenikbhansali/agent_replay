"""Count distinct meanings, verify alias and paired support, separate validity from success."""
from grade469 import EVAL,REF,PUB,sig,load,read,sha,write,DOC,dest,index,code,SEEDS,np,dump,csvfile,sys,os
from pathlib import Path
def audit(s):
    q=load();ref=read(REF)
    assert ref['files']==sig()and ref['public']==sha(PUB)
    z=dest(s);r=read(z/'graded.json')
    assert all(sha(z/k)==v for k,v in r['files'].items())
    sigs={(x['family'],x['side']):tuple(x['truth'])for x in ref['answers'].values() if x['pos']in (0,2)}
    for dt in EVAL:
        goals=set();inputs=set()
        for j in range(30):
            family=index(dt,j)
            for p in [0,1]:
                goals.add(sigs[family,p])
                for v in 'UL':
                    text=q['rows'][code(family,v+str(p))]['prompt'].split('\n\nCurrent task:\n')
                    assert len(text)==2
                    inputs.add(text[-1])
        assert (len(goals),len(inputs))==(60,1)
    x=np.load(z/'cases.npz',allow_pickle=False)
    T=np.array([0,1,0,1,0,0,1,1])
    targets=x['out']==T
    ok=x['out']>=0
    idx={k:i for i,k in enumerate(x['arms'])}
    fx={};stats=[]
    for label,cols in zip(('U','L','agree','conflict'),([0,1],[2,3],[4,7],[5,6])):
        v={}
        for a in 'DMX':
            t=[idx[a+str(k)] for k in SEEDS]
            v[a]=targets[t][:,:,cols],ok[t][:,:,cols]
        for a,b in ['DM','DX','MX']:
            hit,valid=v[a];other,bvalid=v[b]
            joint=valid&bvalid
            gap=hit.astype(int)-other
            add=dict(valid_both=joint,A=hit&joint,B=other&joint,both_gap=gap*joint,
                     uniqueA=hit&~bvalid,uniqueB=other&~valid,only_gap=gap*~joint,contrast=gap)
            assert np.array_equal(add['both_gap']+add['only_gap'],gap)
            for key,y in add.items():fx[label+'_'+a+b+'_'+key]=y.mean((0,2))
            stats.append(dict(label=label,models=a+b,n=joint.size,joint=int(joint.sum()),scoreA=float(hit[joint].mean()),
                scoreB=float(other[joint].mean()),conditional=float(gap[joint].mean()),unconditional=float(gap.mean())))
    d=z/'audit';d.mkdir(exist_ok=True)
    csvfile(d/'rates.csv',stats)
    dump(d,'effects',x['op'],np.ones(120,bool),fx)
    print(write(d/'complete.json',dict(source=sha(z/'graded.json'),script=sha(Path(__file__)),board=sha(DOC),
        cap=1/60,files={p.name:sha(p)for p in sorted(d.glob('*.csv'))})))
if __name__=='__main__':
    os.umask(0o077);audit(sys.argv[1])
