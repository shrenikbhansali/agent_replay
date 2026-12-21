"""Direct comparison of post hoc matching to the feasible controls, on the same paired names."""
import sqlite3,sys,os,csv,collections
from placement729 import ROOT,Path,sha,load,put,write,np,METRICS,OUT as SOURCE
OUT=ROOT/'results/program/736'
BASE='X1_Y1_X2_Y2_X3_Y3_B'
def run(b,kind):
    assert kind in ('short','all')
    path=SOURCE/b/(BASE if kind=='short'else BASE+'_R_I_F_Z_Q_E')
    proof=load(path/'checked.json')
    def data(name):
        p=path/(name+'.csv')
        assert sha(p)==proof['tables'][name]
        with p.open()as f:return list(csv.DictReader(f))
    rows=data('cases');labels=collections.defaultdict(dict);groups={};arms=set()
    for r in rows:
        if int(r['pair'])<0:continue
        k=r['key'];g=int(r['at']),int(r['pair'])
        assert groups.setdefault(k,g)==g
        name=r['policy'];view=r['view']
        if name[0]in 'XY':
            display='full'if r['assignment']=='1'else 'blank'
            assert int(r['assignment'])in (-1,1)
            key=('match'if display==view else 'conflict')+name[-1]+'.'+view
        else:
            key=name+'.'+view
            arms.add(name)
        assert key not in labels[k]
        labels[k][key]=np.array([float(r[m])for m in METRICS])
    assert len(labels)==576 and len(set(groups.values()))==18
    keys=sorted(groups);unit=sorted(set(groups.values()))
    rng=np.random.default_rng(11729)
    boot=np.zeros((10000,len(unit)))
    for u in range(3):
        pos=[i for i,q in enumerate(unit)if q[0]==u]
        assert len(pos)==6
        boot[:,pos]=rng.multinomial(6,[1/6]*6,size=10000)/18
    arrays={}
    for name in sorted(labels[keys[0]]):
        arrays[name]=np.stack([np.mean([labels[k][name]for k in keys if groups[k]==q],0)for q in unit])
    for view in ('full','blank'):
        for arm in ('match','conflict'):
            arrays[arm+'.'+view]=np.mean([arrays[arm+i+'.'+view]for i in '123'],axis=0)
    for name in ['match','conflict']+sorted(arms):
        arrays[name+'.mean']=(arrays[name+'.full']+arrays[name+'.blank'])/2
    out=[]
    for code in ['full','blank','mean']:
        for x,y in [('match','conflict')]+[(p,a)for a in sorted(arms)for p in ('match','conflict')]:
            v=arrays[x+'.'+code];w=arrays[y+'.'+code];d=v-w
            lo,hi=np.quantile(boot@d,[.025,.975],axis=0)
            for j,m in enumerate(METRICS):
                out.append(dict(b=b,view=code,x=x,y=y,metric=m,left=v[:,j].mean(),right=w[:,j].mean(),effect=d[:,j].mean(),
                    lo=lo[j],hi=hi[j],wins=int((d[:,j]>0).sum()),ties=int((d[:,j]==0).sum())))
    main={r['metric']:r for r in data('contrasts')if r['panel']=='all'and r['rep']=='mean'and r['contrast']=='D'}
    for item in out:
        if item['view']=='mean'and item['x']=='match'and item['y']=='conflict':
            ref=main[item['metric']]
            assert all(abs(item[f]-float(ref[g]))<1e-7 for f,g in (('effect','estimate'),('lo','lo'),('hi','hi')))
    dest=OUT/b/kind;dest.mkdir(parents=True,exist_ok=False)
    key=write(dest/'comparisons.csv',out)
    print('verified',put(dest/'checked.json',dict(data=key,job=os.environ['SLURM_JOB_ID'],source=sha(path/'checked.json'),code=sha(Path(__file__)))))
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])
