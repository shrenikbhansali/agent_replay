"""Evaluate single-weight phase switches using archived 809 actions. Include the extra adapter control."""
import sqlite3,os,sys,csv,collections,itertools,time
import compare809 as audit
from compare809 import ROOT,Path,load,sha,put,write,np
OUT=ROOT/'results/program/824'
RULES={'direct':('D.D','D.D'),'expert':('RE.RE','RE.RE'),'old':('RW.RW','RW.RW'),
       'list':('LE.LE','LE.LE'),'balanced':('BE.RE','BE.RE'),'mixed':('BW.RE','BW.RE'),
       'old_switch':('BW.RE','BW.D'),'switch':('BE.RE','BE.D'),'swap':('RE.RE','D.D'),
       'expert_off':('RE.RE','RE.D'),'direct_on':('D.RE','D.D')}
FIELDS=('joint','method','arguments','valid','tokens')
def run(m):
    f=audit.OUT/m;z=load(f/'checked.json');assert z['model']==m
    def read(v):
        path=f/(v+'.csv')
        assert z['files'][v]==sha(path)
        with path.open()as q:yield from csv.DictReader(q)
    levels={(x['group'],x['when'],x['fit']+'.'+x['view']):x for x in read('means')}
    fees={x['fit']:x for x in read('fees')}
    needed=set(itertools.chain(*RULES.values()));keyed=collections.defaultdict(dict)
    for x in read('cases'):
        p=x['fit']+'.'+x['view']
        if p not in needed:continue
        r=(x['key'],int(x['release']),x['api'],int(x['source']),int(x['incoming']),int(x['seen']),int(x['empty']))
        k=(x['when'],p)
        assert k not in keyed[r]
        keyed[r][k]=[int(x[y]) for y in FIELDS]
    keys=sorted(keyed)
    assert len(keys)==1792 and all(len(x)==2*len(needed)for x in keyed.values())
    apis,boot=audit.bootweights([dict(api=a,source=s)for _,_,a,s,*u in keys])
    system=list(RULES)
    raw=np.array([[[keyed[q][k,p]for k,p in zip(('before','after'),scheme,strict=True)]
                  for scheme in RULES.values()]for q in keys],float)
    means=[];effects=[]
    for group in ('all','earlier','incoming','all_novel','incoming_novel','earlier_novel'):
        tables=collections.defaultdict(lambda:collections.defaultdict(list))
        for i,(_,r,a,s,new,seen,empty)in enumerate(keys):
            part=group.split('_')[0]
            if part!='all'and (part=='incoming')!=bool(new):continue
            if group.endswith('_novel')and (seen or empty):continue
            tables[r][a].append(i)
        contributions=np.zeros((50,len(system),2,len(FIELDS)))
        for r,clusters in tables.items():
            for a,indices in clusters.items():contributions[apis[a]]+=raw[indices].mean(axis=0)/len(clusters)/len(tables)
        avg=contributions.sum(axis=0)
        for j,name in enumerate(system):
            costs={k.split('.')[0]for k in RULES[name]}
            assert (len(costs)==2)==(name=='swap')
            step=sum(int(fees[k]['training_steps'])for k in costs)
            for phase,x in enumerate(RULES[name]):
                p=('before','after')[phase]
                assert np.allclose(avg[j,phase],[float(levels[group,p,x][h])for h in FIELDS],atol=1e-10)
            for share in (0.,.25,.50,.75,1.):
                vals=share*avg[j,0]+(1-share)*avg[j,1]
                means.append(dict(model=m,group=group,policy=name,before=share,fits=len(costs),steps=step,**dict(zip(FIELDS,vals,strict=True))))
        if group in audit.GROUPS:
            for share in (0.,.25,.50,.75,1.):
                vals=share*contributions[:,:,0]+(1-share)*contributions[:,:,1]
                draws=(boot@vals.reshape(50,-1)).reshape(len(boot),len(system),-1)
                for r in ('switch','old_switch','expert','swap'):
                    for alt in ('direct','expert','old','balanced','mixed','list'):
                        if r==alt:continue
                        i=system.index(r);j=system.index(alt)
                        diff=vals[:,i].sum(axis=0)-vals[:,j].sum(axis=0)
                        ci=np.quantile(draws[:,i]-draws[:,j],[.025,.975],axis=0)
                        for k,h in enumerate(FIELDS):
                            effects.append(dict(model=m,group=group,policy=r,base=alt,before=share,metric=h,
                                value=diff[k],lo=ci[0,k],hi=ci[1,k]))
    d=OUT/m;d.mkdir(exist_ok=False,parents=True)
    print('verified',put(d/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],model=m,source=sha(f/'checked.json'),
           code=sha(Path(__file__)),files=dict(means=write(d/'means.csv',means),effects=write(d/'effects.csv',effects)))))
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])
