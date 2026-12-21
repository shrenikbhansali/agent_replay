"""Measure old decisions newly left to the reader after policy and memory changes."""
import sqlite3,os,sys,time,collections
import case543 as store
from case543 import ROOT,Path,hx,sha,c,put,load,practice,prior,write
from record531 import read
PLAN=ROOT/'notes/545_pre.md'
OUT=ROOT/'results/program/545'
LIFES=('all','recent')
def support(memory,args):
    v=memory.retrieve(*args)
    if v['conf']>=.8 and v['support']>=3:return v['action']
def select(h,m):
    if h is not None:return ('H',h)
    if m is not None:return ('M',m)
    return ('W',None)
def compare(a,b,cmd):
    was=a[0]!='W';now=b[0]!='W'
    return dict(before=int(was),after=int(now),correct_before=int(a[1]==cmd),
        correct_after=int(b[1]==cmd),back=int(was and not now),
        correct_back=int(was and not now and a[1]==cmd),away=int(now and not was),
        correct_away=int(now and not was and b[1]==cmd),old_wrong=int(was and a[1]!=cmd),
        new_wrong=int(now and b[1]!=cmd),switched=int(was and now and a[0]!=b[0]),
        revised=int(was and now and a[1]!=b[1]),unchanged=int(a==b))
def stages(d):
    archive=read(d);rows,doc=practice.archive(d)
    assert len(archive)%4==0
    block=[4*i//len(archive)+1 for i,r in enumerate(archive)if r['approved']]
    folds=doc['fold'];tests=list(prior(d,rows));reference=load(store.OUT/d/'audit.json')
    assert reference['pins']==store.pin(d)and reference['trials']==sha(store.OUT/d/'trials.json')
    votes=load(store.OUT/d/'trials.json')
    states=collections.defaultdict(dict);info=[]
    for stop in range(1,5):
        for policy in LIFES:
            for fold in range(5):
                train={i for i,b in enumerate(block)if b<=stop and(policy=='all'or b==stop)and folds[i]!=fold}
                cases=[(i,j,*args[-1],cmd,None)for i,j,args,cmd in tests if i in train]
                program=c.programs(cases,len(rows))
                mem=store.Memory(d,rows,set(range(len(rows)))-train)
                if stop==4 and policy=='all':assert program==doc['oof'][fold]
                info.append(dict(version=stop,life=policy,fold=fold,n=len(train),records=len(cases),program=program))
                for z,(i,j,args,cmd)in enumerate(tests):
                    if folds[i]!=fold or block[i]>stop:continue
                    assert i not in train
                    proposed=c.propose(program,args[-1])
                    h=proposed['action']if proposed else None
                    m=support(mem,args)
                    if stop==4 and policy=='all':
                        assert proposed==doc['results'][z]['prediction']
                        y=votes[z]['both'];assert y==dict(**mem.retrieve(*args),right=int(y['action']==cmd))
                    states[z][stop,policy]=(h,m)
    assert len(states)==len(tests)
    return block,tests,states,info
def process(d):
    tic=time.monotonic();block,tests,states,info=stages(d)
    compact=[];totals={};unique=collections.defaultdict(set)
    for z,(i,j,args,cmd)in enumerate(tests):
        v=states[z];b=block[i]
        compact.append(dict(i=i,j=j,block=b,versions={str(t)+w:y for(t,w),y in v.items()}))
        assert len(v)==2*(5-b)
        for t in range(b,4):
            for hmode in LIFES:
                for mmode in (*LIFES,'none'):
                    a=v[t,hmode][0];b2=v[t+1,hmode][0]
                    m=n=None
                    if mmode!='none':
                        m=v[t,mmode][1];n=v[t+1,mmode][1]
                    old=select(a,m)
                    for label,new in [('both',select(b2,n)),('rule',select(b2,m)),('memory',select(a,n))]:
                        delta=compare(old,new,cmd)
                        assert delta['after']-delta['before']==delta['away']-delta['back']
                        assert delta['new_wrong']+delta['correct_after']==delta['after']
                        for cohort in (('past','first')if b==1 else ('past',)):
                            for k in [str(t)+'to'+str(t+1),'all']:
                                key=(hmode,mmode,cohort,k,label)
                                if key not in totals:totals[key]=collections.Counter()
                                totals[key].update(dict(n=1,**delta))
                                if delta['back']:unique[key].add(z)
    data=[]
    for key,x in sorted(totals.items()):
        h,m,cohort,when,change=key
        row=dict(domain=d,rule=h,memory=m,cohort=cohort,boundary=when,change=change,
              different_returns=len(unique[key]),**x)
        data.append(row)
        if when=='all'and cohort=='past'and change=='both':
            print(d,h,m,*[x[t]for t in ('n','before','back','correct_back','away','switched','revised')],flush=True)
    target=OUT/d;target.mkdir(parents=True,exist_ok=False)
    names=[Path(__file__),PLAN,ROOT/'src/case543.py',ROOT/'src/induce534.py',ROOT/'src/record531.py',
           ROOT/'src/audit514.py',c.OUT/(d+'.json'),store.OUT/d/'audit.json']
    print('done',put(target/'report.json',dict(job=os.environ['SLURM_JOB_ID'],pins={str(p.relative_to(ROOT)):sha(p)for p in names},
       versions=put(target/'versions.json',info),rows=put(target/'states.json',compact),
       table=write(target/'summary.csv',data),seconds=time.monotonic()-tic)),flush=True)
if __name__=='__main__':
    os.umask(0o077)
    for d in sys.argv[1:]or c.DOMAINS:process(d)
