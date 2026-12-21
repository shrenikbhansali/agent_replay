"""Within-checkpoint effects of replacing a 96-game memory across repeated probes and orders."""
import sqlite3,os,sys,itertools,collections
import recover677 as exp
import trend564 as tr
from trend564 import ROOT,Path,hx,sha,put,load,write,sheet,np,FIELDS
from recover677 import panel,deploy,src
OUT=ROOT/'results/program/680'
D='home';M='olmo7'
def read(order,arm,code,phases):
    if code=='DR':
        s=''.join(c*3 for c in phases)
        loc=panel.OUT/M/'bank1'/order/(arm+arm+'D')/s
    else:loc=exp.OUT/M/order/arm/D/code/phases
    f=loc/'graded.json';z=load(f)
    a=panel.NS(**z['config'])
    if code=='DR':
        assert panel.dest(a)==loc
        d=panel.loc(a,z['job']);meta=panel.reference(d,a,z['job'])
        assert a.seq==[c*3 for c in phases]and a.h==arm and a.order==order
    else:
        assert vars(exp.config(M,order,arm,a.wjob,D,code,phases))==vars(a)and exp.dest(a)==loc
        d=exp.folder(a,z['job']);meta=exp.reference(d,a,z['job'])
    assert z['source']==sha(d/'complete.json')and z['file']==sha(loc/'episodes.csv')
    arg,j=deploy.fitargs(a,'w');deploy.check.locked(arg,j)
    records=sheet(loc/'episodes.csv');assert len(records)==z['n']
    cases=tr.axis(D);out={};source={}
    for k,token in zip(phases,a.seq,strict=True):
        part=[r for r in records if r['domain']==D and r['stamp']==token]
        assert [r['case']for r in part]==cases
        assert hx([[r['case'],r['mission'],r['initial']]for r in part])==z['frames'][D]
        assert sum(int(r['steps'])for r in part)==meta['charge'][D+token]['decisions']
        out[int(k)]=np.array([[float(r[f])for f in FIELDS]for r in part])
        source[int(k)]=meta['sources'][D+token]
    return out,source,dict(job=z['job'],time=meta['total'],grade=sha(f),frame=z['frames'][D])
def bank(o,k,code):
    if code[1]=='R':return deploy.mstore(D,o,k)
    if code[1]=='U':return exp.sample(D,o,k)
    if code[1]=='F':return deploy.mstore(D,o,0)
    return None
def measure(arm,codes):
    panel.parser.prepare()
    assert arm in 'UG'and len(arm)==1
    assert len(set(codes))==len(codes)and codes[0:2]==('DR','DU')
    cases=tr.axis(D);assert len(cases)==120
    attr=tr.truth()[0][D]
    w,ld=tr.plan([attr[k]['room']for k in cases],10680)
    ref={};panels={};history=[];epochs=[];strata=[];last={};shape=None;detail=[]
    def row(x):return dict(zip(FIELDS,x.mean(axis=0)))
    for o in 'IBR':
        data={};policy={};total=set()
        for c in codes:
            paths={};receipts={}
            phases=('123','456')if c in ('DR','DU')else ('123456',)
            for s in phases:
                mat,source,proof=read(o,arm,c,s)
                ref[o+c+s]=proof
                if shape is None:shape=proof['frame']
                assert proof['frame']==shape
                paths.update(mat);receipts.update(source)
            assert sorted(paths)==list(range(1,7))
            data[c]=np.stack([paths[k]for k in range(1,7)]);policy[c]=receipts
        for k in range(1,7):
            fresh={attr[hx(u)]['family']for u in src.frame.requests(D,o,k)}
            assert len(fresh)==(6 if o=='I'else 1)
            phase=[('current'if attr[u]['family']in fresh else 'earlier'if attr[u]['family']in total else 'later')for u in cases]
            total|=fresh
            for c in codes:
                p=policy[c][k];baseline=policy['DR'][k]
                assert p['file']==baseline['file']and p['actor']==baseline['actor']
                if c[0]=='D':assert p['actions']==baseline['actions']and p['procedure']==baseline['procedure']
                mem=bank(o,k,c)
                if mem is not None:
                    assert len(mem)==96 and hx(mem)==p['prefix']
                    if k==6 and c[1]!='R':assert last.setdefault(c[1],p['prefix'])==p['prefix']
                    count=collections.Counter(attr[x['case']]['family']for x in mem)
                    history.append(dict(order=o,phase=k,code=c,n=len(mem),families=len(count),max_family=max(count.values()),
                         warm=sum(x['case']in {r['case']for r in deploy.mstore(D,o,0)}for x in mem),
                         effective=len(mem)**2/sum(n**2 for n in count.values()),digest=p['prefix']))
                y=data[c][k-1]
                epochs.append(dict(order=o,phase=k,code=c,n=len(y),**row(y)))
                for group in sorted(set(phase)):
                    sub=y[[f==group for f in phase]]
                    strata.append(dict(order=o,phase=k,code=c,group=group,n=len(sub),**row(sub)))
            for j,key in enumerate(cases):
                detail.append(dict(order=o,phase=k,case=key,room=attr[key]['room'],family=attr[key]['family'],group=phase[j],
                     **{c:int(data[c][k-1,j,0])for c in codes}))
        panels[o]=data
    pairs=[('DU','DR')]
    if 'DF'in codes:pairs.extend([('DF','DR'),('DU','DF')])
    if 'OU'in codes:pairs.append(('DU','OU'))
    if 'OR'in codes:pairs.extend([('DR','OR'),('OU','OR')])
    if 'OF'in codes:pairs.extend([('DF','OF'),('OU','OF')])
    for c in ('PP','CC'):
        if c in codes:pairs.extend([('DR',c),('DU',c)])
    means=[];effects=[]
    for scope in ('mean','last','first'):
        avg={};diff={}
        for o in ('I','B','R','BR','IBR'):
            subset=slice(None)if scope=='mean'else slice(-1,None)if scope=='last'else slice(0,1)
            for c in codes:
                each=np.stack([panels[v][c][subset]for v in o]).mean(axis=(0,1))
                assert each.shape==(120,len(FIELDS))
                avg[o,c]=each
                means.append(dict(scope=scope,order=o,code=c,**row(each)))
            for u,v in pairs:diff[o+' '+u+'-'+v]=avg[o,u]-avg[o,v]
            if 'OR'in codes:diff[o+' list x bank']=diff[o+' DU-DR']-diff[o+' OU-OR']
        for c in codes:diff['I-BR '+c]=avg['I',c]-avg['BR',c]
        for u,v in pairs:diff['BR-I '+u+'-'+v]=diff['BR '+u+'-'+v]-diff['I '+u+'-'+v]
        fields=('win','calls','steps','case_actions','tokens','invalid','stuck','at15','rules')
        mat=np.stack([x[:,[FIELDS.index(f)for f in fields]]for x in diff.values()],axis=1)
        boot=w@mat.reshape(len(cases),-1)
        lo,hi=np.quantile(boot,[.025,.975],axis=0).reshape((2,len(diff),len(fields)))
        for j,name in enumerate(diff):
            if scope=='mean'and name.endswith('DU-DR'):print(name,round(mat[:,j,0].mean()*100,3),round(lo[j,0]*100,3),round(hi[j,0]*100,3))
            for t,f in enumerate(fields):
                val=mat[:,j,t];delete=ld@val
                effects.append(dict(scope=scope,contrast=name,metric=f,estimate=val.mean(),lo=lo[j,t],hi=hi[j,t],
                    min_drop=delete.min(),max_drop=delete.max()))
    return dict(means=means,effects=effects,stages=epochs,history=history,strata=strata,cases=detail),ref
def main(arm,*extra):
    codes=('DR','DU')+tuple(extra)
    docs,refs=measure(arm,codes)
    loc=OUT/arm/('_'.join(codes));loc.mkdir(exist_ok=False,parents=True)
    print('verified',put(loc/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],references=refs,policies=codes,resamples=tr.K,
        code={p.name:sha(p)for p in map(Path,[__file__,tr.__file__,exp.__file__])},
        files={k:write(loc/(k+'.csv'),v)for k,v in docs.items()})))
if __name__=='__main__':
    os.umask(0o077);main(*sys.argv[1:])
