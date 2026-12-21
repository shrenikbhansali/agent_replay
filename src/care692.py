"""Whole trajectory component comparisons for uniform training under the two blocked schedules."""
import sqlite3,sys,os,collections,itertools
import exposure680 as cross
from exposure680 import ROOT,Path,load,sha,hx,put,write,sheet,np,FIELDS,tr,panel,deploy,src
OUT=ROOT/'results/program/692'
def original(code):
    mode=code[0]
    d=panel.OUT/'olmo7'/'bank1'/'I'/('UU'+mode)/'666'
    p=d/'graded.json';z=load(p);a=panel.NS(**z['config'])
    assert a.seq==['666']and a.mode==mode and a.w==a.h=='U'and panel.dest(a)==d
    log=panel.loc(a,z['job']);m=panel.reference(log,a,z['job'])
    assert z['source']==sha(log/'complete.json')and z['file']==sha(d/'episodes.csv')
    deploy.check.locked(*deploy.fitargs(a,'w'))
    records=sheet(d/'episodes.csv')
    part=[r for r in records if r['domain']=='home']
    assert [r['case']for r in part]==tr.axis('home')
    assert hx([[r['case'],r['mission'],r['initial']]for r in part])==z['frames']['home']
    assert sum(int(r['steps'])for r in part)==m['charge']['home666']['decisions']
    return {6:np.array([[float(r[f])for f in FIELDS]for r in part])},{6:m['sources']['home666']},dict(job=z['job'],grade=sha(p),frame=z['frames']['home'])
def retrieve(codes):
    ref={};data={};allcases=tr.axis('home')
    assert len(allcases)==120
    frame=None
    for o in 'IBR':
        base={}
        for c in codes:
            values={};receipts={}
            for seg in (('6',)if c in ('CC','PP')and o=='I'else ('123','456')if c in ('PP','DU','DR')else ('123456',)):
                x,q,v=original(c)if seg=='6'else cross.read(o,'U',c,seg)
                if frame is None:frame=v['frame']
                assert frame==v['frame']
                ref[o+c+seg]=v
                values.update(x);receipts.update(q)
            for i,row in values.items():
                u=receipts[i]
                assert base.setdefault(i,u['file'])==u['file']
                if c in ('CC','PP'):assert np.all(row[:,FIELDS.index('case_actions')]==0)
                if c=='PP':assert u['actions']==hx([])
                data[o,c,i]=row
    return ref,data
def main(*other):
    panel.parser.prepare()
    assert all(k in ('OR','OF')for k in other)
    codes=('DR','DU','DF','OU','CC','PP')+other
    metadata,data=retrieve(codes)
    attr=tr.truth()[0]['home'];cases=tr.axis('home')
    w,ld=tr.plan([attr[k]['room']for k in cases],10692)
    counts=[];out=[];stages=[]
    metrics=('win','tokens','calls','steps','invalid','stuck','at15','automated','rules','case_actions')
    def means(r):return {f:r[:,FIELDS.index(f)].mean()for f in metrics}
    for (o,c,i),val in sorted(data.items()):
        stages.append(dict(order=o,phase=i,policy=c,**means(val)))
    for phase in ('all','end'):
        x={};both={}
        seq=range(1,7)if phase=='all'else [6]
        for o in (['B','R','BR']if phase=='all'else ['I','B','R','BR']):
            for c in codes:
                v=np.stack([data[q,c,i]for q in o for i in seq]).mean(0)
                x[o,c]=v
                counts.append(dict(panel=phase,order=o,policy=c,**means(v)))
            for l,r in itertools.combinations(codes,2):both[o+' '+l+'-'+r]=x[o,l]-x[o,r]
            if 'OR'in codes:both[o+' renewal by library']=(x[o,'DU']-x[o,'DR'])-(x[o,'OU']-x[o,'OR'])
        if phase=='end':
            for c in codes:both['I-BR '+c]=x['I',c]-x['BR',c]
        arr=np.stack([r[:,[FIELDS.index(f)for f in metrics]]for r in both.values()],axis=1)
        lo,hi=np.quantile(w@arr.reshape(120,-1),[.025,.975],axis=0).reshape(2,len(both),len(metrics))
        for i,name in enumerate(both):
            for j,f in enumerate(metrics):
                v=arr[:,i,j];d=ld@v
                out.append(dict(panel=phase,contrast=name,metric=f,mean=v.mean(),lo=lo[i,j],hi=hi[i,j],min_drop=d.min(),max_drop=d.max()))
    loc=OUT/('_'.join(other)or 'main');loc.mkdir(parents=True,exist_ok=False)
    files={k:write(loc/(k+'.csv'),z)for k,z in dict(stages=stages,effects=out,means=counts).items()}
    print('verified',put(loc/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],files=files,parents=metadata,resamples=tr.K,
             code={p.name:sha(p)for p in map(Path,[__file__,cross.__file__,tr.__file__])})))
if __name__=='__main__':
    os.umask(0o077);main(*sys.argv[1:])
