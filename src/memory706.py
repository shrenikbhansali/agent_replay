"""Complete the preregistered three-way contrasts on paired environment outcomes."""
import sqlite3,sys,os,collections,itertools
import exposure680 as parent
from exposure680 import ROOT,Path,hx,put,sha,load,sheet,write,tr,np
OUT=ROOT/'results/program/706'
DOC=ROOT/'notes/695_pre.md'
SRC=parent.OUT/'U'/'DR_DU_DF_OU_OR_OF'
def main():
    check=SRC/'checked.json';receipt=load(check);codes=receipt['policies']
    assert set(codes)=={'DR','DU','DF','OU','OR','OF'}
    for f in ('cases','means','effects'):assert receipt['files'][f]==sha(SRC/(f+'.csv'))
    obs=sheet(SRC/'cases.csv');assert len(obs)==2160
    book={(r['case'],r['order'],int(r['phase'])):r for r in obs}
    assert len(book)==len(obs)
    cases=sorted(set(z['case'] for z in obs));assert len(cases)==120
    room=[book[k,'I',1]['room'] for k in cases]
    for (k,o,i),z in book.items():assert z['room']==room[cases.index(k)]and all(z[c]in ('0','1')for c in codes)
    w,drop=tr.plan(room,10706)
    raw=sheet(SRC/'means.csv')
    report=[];data=[]
    for tag,stages in [('mean',range(1,7)),('last',[6]),('first',[1])]:
        delta={};pooled={}
        for schedule in ('I','B','R','BR'):
            for c in codes:
                y=np.array([[int(book[k,o,i][c])for o in schedule for i in stages]for k in cases])
                assert y.shape==(120,len(schedule)*len(stages))
                pooled[schedule,c]=y.mean(1)
                [core]=[float(r['win'])for r in raw if r['scope']==tag and r['code']==c and r['order']==schedule]
                assert abs(y.mean()-core)<1e-10
                data.append(dict(scope=tag,order=schedule,code=c,n=y.size,total=y.sum(),win=y.mean()))
            for base in 'RF':
                for lists in 'DO':delta[schedule,base,lists]=pooled[schedule,lists+'U']-pooled[schedule,lists+base]
                delta[schedule,base,'DxO']=delta[schedule,base,'D']-delta[schedule,base,'O']
        for base in 'RF':
            for c in ('D','O','DxO'):delta['BR-I',base,c]=delta['BR',base,c]-delta['I',base,c]
        for (schedule,base,c),x in delta.items():
            lo,hi=np.quantile(w@x,[.025,.975]);j=drop@x
            report.append(dict(scope=tag,order=schedule,comparator=base,rules=c,effect=x.mean(),lo=lo,hi=hi,
                  min_drop=j.min(),max_drop=j.max(),positive=int((x>0).sum()),negative=int((x<0).sum())))
    OUT.mkdir(exist_ok=False,parents=True)
    files={k:write(OUT/(k+'.csv'),r)for k,r in dict(effects=report,means=data).items()}
    print('verified',put(OUT/'verified.json',dict(job=os.environ['SLURM_JOB_ID'],source=sha(check),plan=sha(DOC),
        files=files,units=len(set(room)),repeats=tr.K,code=sha(Path(__file__)))))
if __name__=='__main__':
    os.umask(0o077);main()

