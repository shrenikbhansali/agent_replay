"""Action format, practice, and ranking. The unit of uncertainty is a complete seed column."""
import sqlite3,sys,os,itertools,collections
import play796 as trial
import score780 as prior
from play796 import ROOT,Path,put,load,hx,sha,src,env
from score780 import np,write,DRAWS
OUT=ROOT/'results/program/797'
METRICS=prior.METRICS+('numbers','texts','number_share','one_share','first_number','first_one','first_varied')
TESTS=('win','reward','won12','actions','tokens','first_picked','first_one','first_top','valid_share')
def plans(block):
    assert block in ('main','base','all')
    arms='NR'if block=='main'else'NRBS'
    jobs=[(f,v,'NR')for f in 'DI'for v in arms]
    if block=='all':jobs.extend((f,v,'PC')for f in 'DI'for v in 'NR')
    return jobs
def gather(m,block):
    proofs,cases,ns,groups=prior.gather(m,'base')
    names=['O'+k if len(k)==2 else k for k in ns]
    for k,table in cases.items():
        cases[k]={'O'+v if len(v)==2 else v:row for v,row in table.items()}
    refs={'780':proofs}
    for f,v,w in plans(block):
        lines,z,h=trial.access(m,f,v,w)
        refs[f+v+w]=h
        assert len(lines)==len(w)*896
        names.extend([f+v+a for a in w])
        for obs in lines:
            k=obs['level'],obs['seed']
            assert obs['case']==hx(k)and obs['weights']==v and obs['form']==f and obs['view']in w
            u=f+v+obs['view'];ref=cases[k]['T']
            assert u not in cases[k]
            assert all(obs[l]==ref[l]for l in ('group','familiar','conventional','same_initial','first_context','first_rule','first_initial','mission'))
            cases[k][u]=obs
    assert len(set(names))==len(names)and len(cases)==896
    for k,row in cases.items():
        assert set(row)==set(names)
        proof={};common=row['DNN']
        for u,obs in row.items():
            if len(u)<3 or u[0]not in 'DI':continue
            v=u[-1]
            assert all(obs[l]==common[l]for l in ('first_default','first_neutral','first_varied'))
            assert obs['first_varied']==int(obs['first_default']!=obs['first_neutral'])
            assert obs['first_picked']==int(obs['first_default']==obs['first_cmd'])
            assert obs['first_move']==obs['first_varied']*int(v in 'RP')
            assert proof.setdefault(v,obs['first_prompt'])==obs['first_prompt']
            assert obs['first_book']==row[u[:2]+('R'if v in 'RC'else'N')]['first_book']
            assert obs['first_order']==row[u[:2]+('R'if v in 'RP'else'N')]['first_order']
            assert obs['first_top']==int(obs['first_cmd']==obs['first_default'if v in 'RP'else'first_neutral'])
            assert obs['first_no']==int(obs['first_cmd']==obs['first_default'if v in 'RC'else'first_neutral'])
            if not obs['first_varied']:assert obs['first_prompt']==common['first_prompt']
    return refs,cases,names,groups
def measures(x):
    a=prior.measures(x)
    if 'numbers'not in x:
        # The previous full-text runs and the fixed controls have no number column.
        return a+[0,x['legal']if x['calls']else 0,0,0,0,0,0]
    return a+[x['numbers'],x['texts'],x['numbers']/x['cmds'],x['ones']/x['cmds'],
             int(x['first_code']=='I'),x['first_no'],x['first_varied']]
def effects(names):
    # Build coefficients with subtraction on aligned rows. Each sums to zero.
    out={}
    def add(tag,c):
        assert tag not in out and c and set(c)<=set(names)and abs(sum(c.values()))<1e-8
        out[tag]=c
    def minus(a,b):return {u:out[a].get(u,0)-out[b].get(u,0)for u in set(out[a])|set(out[b])}
    for f in 'ODI':
        for p in 'NRBS':
            h=f+p
            if h+'N'not in names:continue
            add(h+'.deploy',{h+'R':1,h+'N':-1})
            if h+'P'in names:
                add(h+'.code',{h+'R':.5,h+'C':.5,h+'P':-.5,h+'N':-.5})
                add(h+'.position',{h+'R':.5,h+'P':.5,h+'C':-.5,h+'N':-.5})
                add(h+'.joint',{h+'R':1,h+'N':1,h+'P':-1,h+'C':-1})
            for w in 'NR':
                key=h+w
                for ref in ('I','T','ONN','ORR','OBR','OSR','OBN','DNN','DRR','INN','IRR',f+'BR',f+'SR'):
                    if ref in names and ref!=key and key+'-'+ref not in out:add(key+'-'+ref,{key:1,ref:-1})
        for which in ('deploy','code','position','joint'):
            a=f+'R.'+which;b=f+'N.'+which
            if a in out:add(f+'.'+which,minus(a,b))
    for q in ('deploy','code','position','joint'):
        if 'I.'+q in out:add('I-D.'+q,minus('I.'+q,'D.'+q))
    add('D-O.deploy',minus('D.deploy','O.deploy'))
    for f in 'ID':
        for v in 'NR':
            for w in 'NR':
                ref='O'+v+w;key=f+v+w
                if key+'-'+ref not in out:add(key+'-'+ref,{key:1,ref:-1})
    return out
def readout(m,cases,names,levels):
    keys=sorted(cases);index={k:i for i,k in enumerate(keys)}
    cube=np.array([[measures(cases[k][u])for u in names]for k in keys],float)
    assert cube.shape==(896,len(names),len(METRICS))
    opts=effects(names)
    coeff=np.asarray([[x.get(k,0)for k in names]for x in opts.values()])
    mult=np.random.default_rng(12780).multinomial(32,[1/32]*32,size=DRAWS)/32
    tables=collections.defaultdict(list);cells={}
    def tab(name,group,y,desc):
        for label,values in zip(names,y,strict=True):
            data=dict(zip(METRICS,values,strict=True))
            if len(label)<3 or label[0]=='O':
                for a in ('numbers','texts','number_share','one_share','first_number','first_one','first_varied'):data[a]=''
            tables[name].append(dict(model=m,group=group,system=label,**desc,**data))
    for group,items in [*levels.items(),('dependent',levels['earlier']+levels['incoming']),('all',sorted({k[0]for k in keys}))]:
        ix=np.array([[index[level,seed]for seed in env.SERVE]for level in items])
        z=cube[ix]
        assert z.shape[:2]==(len(items),32)
        cells[group]=z.mean(0)
        tab('means',group,z.mean((0,1)),dict(n=ix.size,levels=len(items)))
        for label,attr in [('new_mission','familiar'),('new_start','same_initial'),('first_changed','first_varied')]:
            valid=[k for k in keys if k[0]in items and (cases[k]['DNN'][attr]if label=='first_changed'else not cases[k]['T'][attr])]
            if valid:
                tab('means',group+'_'+label,cube[[index[k]for k in valid]].mean(0),dict(n=len(valid),levels=len({k[0]for k in valid})))
        if group in ('earlier','untrained','incoming'):
            for j,level in enumerate(items):tab('levels',group,z[j].mean(0),dict(level=level,n=32))
        diffs=collections.defaultdict(list)
        for j,level in enumerate(items):
            for a,seed in enumerate(env.SERVE):
                line=cases[level,seed];moving=line['DNN']['first_varied']
                for name in names:
                    if len(name)<3 or name[0]not in 'DI'or name[-1]!='N':continue
                    for suffix in ('R','P','C'):
                        if name[:2]+suffix not in line:continue
                        x,y=line[name],line[name[:2]+suffix]
                        delta=y['first_picked']-x['first_picked']
                        diff=x['first_cmd']!=y['first_cmd']
                        diffs[name[:2]+'.'+suffix].append([moving,diff,diff*moving,delta,delta*moving,
                            x['win']*(1-y['win']),y['win']*(1-x['win']),x['win']*y['win']])
        for code,x in diffs.items():
            vals=np.array(x)
            assert len(vals)==ix.size
            names0='moving different switched net net_moving lost gained both'.split()
            counts=dict(zip(names0,vals.sum(0).tolist(),strict=True))
            tables['switches'].append(dict(model=m,group=group,code=code,n=len(vals),**counts))
    cells['earlier-incoming']=cells['earlier']-cells['incoming']
    for group,z in cells.items():
        for metric in TESTS:
            value=z[:,:,METRICS.index(metric)]@coeff.T
            est=value.mean(0)
            lower,upper=np.quantile(mult@value,[.025,.975],axis=0)
            for tag,point,lo,hi in zip(opts,est,lower,upper,strict=True):
                if metric=='first_one' and any(len(u)!=3 or u[0]=='O' for u in opts[tag]):continue
                tables['effects'].append(dict(model=m,group=group,contrast=tag,metric=metric,value=point,lo=lo,hi=hi))
    for key,table in cases.items():
        for label,row in table.items():
            if len(label)==3 and label[0]in 'DI':tables['data'].append(dict(system=label,**row))
    return tables
def main(m,block):
    refs,cases,names,groups=gather(m,block)
    tables=readout(m,cases,names,groups)
    d=OUT/m/block;d.mkdir(exist_ok=False,parents=True)
    files={k:write(d/(k+'.csv'),v)for k,v in tables.items()}
    print('verified',put(d/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],sources=refs,files=files,
          code={q.name:sha(q)for q in map(Path,[__file__,prior.__file__,trial.__file__])})))
if __name__=='__main__':os.umask(0o077);main(*sys.argv[1:])
