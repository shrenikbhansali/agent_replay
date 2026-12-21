"""Common readout for fully closed states on the never-trained longitudinal development panel."""
import sqlite3,os,sys,collections
import field568 as field
import trend564 as trend
from trend564 import ROOT,Path,sha,hx,put,load,DS,FIELDS,np,sheet,write
OUT=ROOT/'results/program/572'
def include(view,protocol,v,points,label):
    loc=field.OUT/protocol/view.model/('bank'+view.draw)/view.order/(v+v+'D')/points
    cert=loc/'graded.json';z=load(cert);job=z['job']
    c=z['config']
    a=field.config(protocol,view.model,view.draw,view.order,v,c['wjob'],v,c['wjob'],'D',points)
    assert vars(a)==c and field.dest(a)==loc
    assert field.resolve(a,'w')==field.resolve(a,'h')
    assert z['file']==sha(loc/'episodes.csv')
    data=sheet(loc/'episodes.csv')
    assert len(data)==z['n']==528*len(a.seq)
    origin=field.panel.loc(a,job)
    assert sha(origin/'complete.json')==z['source']
    end=field.panel.reference(origin,a,job)
    name=str(loc.relative_to(ROOT))
    view.certs[name]=dict(pin=sha(cert),job=job,duration=end['total'],verify=z['time'])
    for p in a.seq:
        key=label+p
        assert key not in view.tables
        view.tables[key]={}
        for d in DS:
            rows=[x for x in data if x['domain']==d and x['stamp']==p]
            assert [x['case']for x in rows]==trend.axis(d)
            assert hx([[r['case'],r['mission'],r['initial']]for r in rows])==z['frames'][d]
            assert sum(int(x['steps'])for x in rows)==end['charge'][d+p]['decisions']
            view.tables[key][d]=rows
            view.timing.append(dict(name=key,job=job,domain=d,n=len(rows),seconds=end['timing'][d+p]))
    return a.wjob
def run(m,draw,order,mode,arms):
    assert mode in ('own','spend','source')
    if mode=='own':field.own.prepare()
    else:field.up.parser.prepare()
    assert len(set(arms))==len(arms)and arms.startswith('UG')
    expected={'own':'UGENKM','spend':'UGVJ','source':'UG'}
    assert set(arms)<=set(expected[mode])
    view=trend.View(m,draw,order)
    view.read('start','--D','000',baseline=True)
    view.read('T','--T','000',fixed=True)
    view.read('X','--X','000',fixed=True)
    jobs={};labels=[]
    for v in arms:
        which={'own':['own'],'source':['own','common'],'spend':['spend'if v in 'VJ'else'common']}[mode]
        for protocol in which:
            label=v if mode!='source'or protocol=='own'else v+'T'
            labels.append(label)
            for p in ('111222333','444555666'):
                if protocol=='common':
                    view.read(label,v+v+'D',p,True)
                    job=trend.receipts(m,draw,order,[v])[0][v]
                else:job=include(view,protocol,v,p,label)
                assert jobs.setdefault(label,job)==job
    if mode=='source':
        pairs=[('G','U'),('GT','UT'),('G','GT'),('U','UT')]
    elif mode=='spend':
        pairs=[('G','U')]
        for v in 'VJ':
            if v in labels:pairs.extend([('G',v),('U',v)])
        if 'V'in labels and 'J'in labels:pairs.append(('V','J'))
    else:
        pairs=[('G','U')]
        for v in 'ENKM':
            if v in labels:pairs.extend([('G',v),('U',v)])
    pairs.extend((v,'start')for v in labels)
    pairs.extend((v,'T')for v in labels)
    arrays,keys,sigs,seen=trend.ordered(view.tables)
    attr,changes=trend.truth();main=trend.plans(attr,keys);alt=trend.plans(attr,keys,True)
    history={d:{v:np.stack([arrays[v+str(i)*3][d]for i in range(1,7)])for v in labels}for d in DS}
    results=[];summary=[];sensitivity=[];joint=[]
    for step in (1,2,3,4,5,6,'mean'):
        sample={}
        for d in DS:
            by={k:arrays[k][d]for k in ('start','T')}
            by.update({v:z.mean(0)if step=='mean'else z[step-1]for v,z in history[d].items()})
            if step!='mean':
                for a,b in pairs:
                    x=by[a][:,0];y=by[b][:,0]
                    joint.append(dict(stage=step,domain=d,contrast=a+'-'+b,n=len(x),both=int(x@y),gain=int(x@(1-y)),
                                 loss=int((1-x)@y),neither=int((1-x)@(1-y))))
            sample[d]=by
        results.extend(trend.differences(sample,pairs,main,step))
        summary.extend(trend.totals(sample,step))
        if step in ('mean',6):sensitivity.extend(trend.differences(sample,pairs,alt,step,'level'))
    extra=arrays['X']['shop']
    summary.append(dict(stage='reference',domain='shop',arm='X',**trend.asrow(extra.mean(0))))
    results.extend(trend.differences({'shop':dict(sample['shop'],X=extra)},[(v,'X')for v in labels],main,'mean'))
    instances=[]
    for d,items in sample.items():
        for v,mat in items.items():
            for j,k in enumerate(keys[d]):
                instances.append(dict(domain=d,case=k,arm=v,new=seen[d][j][0],unseen_success=seen[d][j][1],**trend.asrow(mat[j])))
    loc=OUT/m/('bank'+draw)/order/mode/arms
    trend.store(loc,dict(summary=summary,effects=results,sensitivity=sensitivity,joint=joint,per_goal=instances),view,
                   dict(learning=jobs,frames=sigs,analysis=sha(Path(__file__)),adapter=sha(Path(field.__file__))))
    for row in results:
        if row['stage']=='mean'and row['metric']=='win'and row['domain']=='mean':
            print('effect',row['contrast'],*(round(100*row[k],3)for k in ('estimate','lo','hi')))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
