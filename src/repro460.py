"""Wave zero. Unmodified analysis functions replayed on stored inputs with fresh output paths."""
import agent_signals
from board448 import OUT,ROOT,sha,read,write
import pool439 as p,cross458 as c,factor459 as f
from pathlib import Path
import csv,itertools,sys,os,math
OLD=p.HERE
T=ROOT/'results'/'program'/'460'
def compare(old,new):
    if sha(old)==sha(new):return dict(exact=True,original=sha(old),current=sha(new),max_abs=0.)
    n=0;err=0.
    with old.open() as a,new.open() as b:
        for x,y in itertools.zip_longest(csv.reader(a),csv.reader(b)):
            assert len(x)==len(y)
            for l,r in zip(x,y):
                if l==r: continue
                val=abs(float(l)-float(r));err=max(err,val)
                assert val<=1.e-11,(old,l,r,val)
                n+=1
    return dict(exact=False,original=sha(old),current=sha(new),max_abs=err,changed=n)
def replay(what):
    d=T/(what+'_'+os.environ['SLURM_JOB_ID'])
    d.mkdir(exist_ok=False)
    files=[];certs={}
    if what=='factor':
        source=OUT/'factor459'
        h=read(source/'manifest.json')
        assert h['code']==sha(Path(f.__file__)) and h['source']==sha(OUT/'results'/'complete.json')
        (d/'results').symlink_to(OUT/'results',target_is_directory=True)
        f.OUT=d
        f.run()
        for key,v in h['output'].items():
            assert v==sha(source/key)
            files.append((source/key,d/'factor459'/key))
        certs['factor459']=sha(source/'manifest.json')
    else:
        assert what in ('1','7')
        s=what
        src=OLD/f'pooled_{s}'
        hist=read(src/'complete.json')
        assert all(sha(ROOT/'src'/(u+'.py'))==v for u,v in hist['source'].items())
        p.HERE=d
        p.run(s)
        out=d/src.name
        assert read(out/'complete.json')['inputs']==hist['inputs']
        certs['439']=sha(src/'complete.json')
        for key,v in hist['files'].items():
            assert sha(src/key)==v
            files.append((src/key,out/key))
        c.HERE=d
        for g in c.GREEDY:
            tag=s+'_'+g
            src=OLD/'cross458'
            card=read(src/(tag+'.json'))
            assert card['code']==sha(Path(c.__file__))
            c.run(s,g)
            test=read(d/'cross458'/(tag+'.json'))
            assert test['files']==card['files'] and card['csv']==sha(src/(tag+'.csv'))
            files.append((src/(tag+'.csv'),d/'cross458'/(tag+'.csv')))
            certs[tag]=sha(src/(tag+'.json'))
    report={str(a.relative_to(ROOT)):compare(a,b) for a,b in files}
    print('matched',len(report),sum(v['exact']for v in report.values()),max(v['max_abs']for v in report.values()),flush=True)
    print('complete',write(d/'complete.json',dict(study=what,report=report,certs=certs,code=sha(Path(__file__)),plan=sha(ROOT/'notes'/'460_pre.md'))))
if __name__=='__main__':replay(sys.argv[1])
