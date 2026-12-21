"""Matched estimates for each paired rehearsal allocation (540). No fit, no data export."""
import sqlite3
from audit538 import (ROOT,Path,write,sha,put,os,sys,load_domain,analyze,report,read,
                     NAMES,FIELDS,summarise,np)
OUT=ROOT/'results/program/542'
PLAN=ROOT/'notes/540_pre.md'
PAIRS=('KJ','DL','SV')
def evaluate(m,draw,cases='KJDLSV',which='all',add='UR'):
    assert cases in (*PAIRS,'KJDLSV')and add in ('UR','URACF')
    arms=add+cases;domains=list(NAMES)if which=='all'else [which]
    assert all(d in NAMES for d in domains)
    summary=[];details=[];records={};proof={};curves=[]
    path=OUT/m/('bank'+draw)/(arms+'_'+which)
    presample=ROOT/f'results/program/540/{m}_{draw}.json'
    ref=read(presample);assert ref['pins']['540_pre.md']==sha(PLAN)
    for pair in PAIRS:
        a,b=pair
        if a in cases:
            assert ref['removed'][a]==ref['removed'][b]
            for d in domains:
                for name in ['covered','n']:
                    assert ref['arms'][a]['by'][d][name]==ref['arms'][b]['by'][d][name]
    for d in domains:
        data,groups,mask,pins=load_domain(d,m,draw,arms,'PH')
        proof[d]=pins
        summary.extend(summarise(d,data,groups,mask))
        outcomes={}
        for v in arms:
            solo=data[v+'P'];assisted=data[v+'H']
            for k in range(11):
                p=k/10
                mixture=(1-p)*assisted+p*solo
                curves.append(dict(domain=d,arm=v,unavailable=p,**dict(zip(FIELDS,mixture.mean(0)))))
        tests=['RU']+[pair for pair in PAIRS if pair[0]in cases]+[v+w for v in cases for w in add]
        for a,b in tests:
            head=a+'-'+b+'_'
            h=data[a+'H']-data[b+'H'];p=data[a+'P']-data[b+'P']
            for mode,Y in [('P',p),('H',h),('average',(p+h)*.5),('interaction',h-p)]:
                cname=head+mode;outcomes[cname]=Y
                for k,idx in mask.items():
                    if not idx.any():continue
                    values=Y[idx]
                    details.append(dict(domain=d,contrast=cname,group=k,n=len(values),
                       gain=int((values[:,0]>0).sum()),loss=int((values[:,0]<0).sum()),**dict(zip(FIELDS,values.mean(0)))))
        records[d]=analyze(d,outcomes,groups,'PH')
        print(d,' '.join(v+':'+','.join(str(int(data[v+x][:,0].sum()))for x in 'PH')for v in arms),flush=True)
    intervals=report(records)
    if which=='all':
        for v in arms:
            for k in range(11):
                vals=[[x[f]for f in FIELDS]for x in curves if x['domain']!='mean'and x['arm']==v and x['unavailable']==k/10]
                assert len(vals)==len(domains)
                curves.append(dict(domain='mean',arm=v,unavailable=k/10,**dict(zip(FIELDS,np.mean(vals,axis=0)))))
    for x in intervals:
        if x['metric']=='win'and x['domain']==('mean'if which=='all'else which)and x['contrast'][0]+x['contrast'][2]in (*PAIRS,'KU','KR'):
            print(x['domain'],x['contrast'],*[round(x[k]*100,2)for k in ('estimate','lo','hi')])
    path.mkdir(exist_ok=False,parents=True)
    files={k:write(path/(k+'.csv'),t)for k,t in dict(means=summary,comparisons=intervals,breakdown=details,mixtures=curves).items()}
    pins={str(p.relative_to(ROOT)):sha(p)for p in [Path(__file__),PLAN,presample,ROOT/'notes/538_pre.md',
        *[ROOT/f'src/{s}.py'for s in ('audit538','audit514','shop_world','trace499','cover540')],
        ROOT/'results/program/521/split.json',ROOT/'results/program/518/split.json']}
    print('done',put(path/'receipt.json',dict(proofs=proof,files=files,pins=pins,job=os.environ['SLURM_JOB_ID'])))
if __name__=='__main__':
    os.umask(0o077);evaluate(*sys.argv[1:])
