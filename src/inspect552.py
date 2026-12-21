"""Paired analysis of the four modes of episodic decision memory on live games."""
import sqlite3,sys,os,collections
from audit538 import ROOT,Path,sha,put,hx,write,np,NAMES,FIELDS,analyze,report,summarise,runfile,membership
from paths539 import histories
OUT=ROOT/'results/program/552'
PLAN=ROOT/'notes/544_pre.md'
CASES=('SH','SD','SY','EP','SE','HP')
def origin(e):
    if e['rule']==100:return 'retrieved'
    if e['rule']is not None:return 'rule'
    return 'reader'if e['reader']else'hash'
def divergence(a,b):
    assert a['case']==b['case']and a['mission']==b['mission']and a['first']==b['first']
    for j,(l,r)in enumerate(zip(a['path'],b['path'])):
        assert l['before']==r['before']
        if l['cmd']!=r['cmd']:
            source=origin(l)+'-'+origin(r)
            assert source not in ('hash-hash','rule-rule')
            if source=='reader-reader':assert l['reader']['digest']==r['reader']['digest']
            return source,j
        assert l['after']==r['after']
    assert len(a['path'])==len(b['path'])and a['score']==b['score']and a['win']==b['win']
    return 'equal',len(a['path'])
def load(d,m,v,draw):
    first=None;proof={};data={};hist={};usage=[]
    for mode in 'PHSDEY':
        zs,cert,rows=histories(d,m,v,draw,mode)
        signature=hx([[x[p]for p in ('case','mission','initial','family','room','new','unseen_success')]for x in rows])
        if first is None:
            first=signature;groups,novel=membership(d,rows)
        assert first==signature
        info=dict(domain=d,arm=v+mode,n=len(rows))
        for key in ('rule_commands','case_commands','case_triggers','case_queries','case_reads'):
            info[key]=sum(int(r.get(key,r['automated']if key=='rule_commands'else 0))for r in rows)
        assert sum(int(r['automated'])for r in rows)==info['rule_commands']+info['case_commands']
        usage.append(info)
        proof[mode]=cert;hist[mode]=zs
        data[mode]=np.asarray([[float(x[q])for q in FIELDS]for x in rows])
    assert len(set(x['training']for x in proof.values()))==1
    return data,hist,proof,groups,novel,usage
def evaluate(m,v,draw,which='all'):
    domains=list(NAMES)if which=='all'else [which]
    records={};proofs={};summary=[];changes=[];usage=[]
    for d in domains:
        tables={};common=None;diff={};proofs[d]={}
        for host,code,seed in [(m,v,draw),('fixed','N','0')]:
            data,hist,proof,groups,novel,cost=load(d,host,code,seed)
            if common is None:
                common=(proof['P']['frame'],groups,novel)
            assert common[0]==proof['P']['frame']and np.array_equal(groups,common[1])and np.array_equal(novel,common[2])
            proofs[d][code]=proof;usage.extend(cost)
            tables.update({code+k:a for k,a in data.items()})
            for x,y in CASES:
                name=code+'_'+x+'-'+y
                eff=diff[name]=data[x]-data[y]
                summary_source=collections.defaultdict(list)
                for i,(a,b)in enumerate(zip(hist[x],hist[y])):
                    source,j=divergence(a,b)
                    for field in ('all',source,'novel'if novel[i]else'familiar'):summary_source[field].append(i)
                for src,idx in sorted(summary_source.items()):
                    group=eff[idx]
                    changes.append(dict(domain=d,contrast=name,subgroup=src,n=len(idx),gains=int(sum(group[:,0]>0)),
                                losses=int(sum(group[:,0]<0)),**dict(zip(FIELDS,group.mean(0)))))
        for k in 'SDEY':diff[v+k+'-N'+k]=tables[v+k]-tables['N'+k]
        for pair in ('SH','SD','EP'):
            name='_'+pair[0]+'-'+pair[1]
            diff[v+'-N'+name]=diff[v+name]-diff['N'+name]
        records[d]=analyze(d,diff,groups,'PHSDEY')
        summary.extend(summarise(d,tables,groups,dict(all=np.ones(len(novel),bool),novel=novel,familiar=~novel)))
        print(d,' '.join(k+'='+str(int(x[:,0].sum()))for k,x in tables.items()),flush=True)
    table=report(records)
    for x in table:
        if x['metric']in ('win','calls')and x['contrast']in (v+'_S-H',v+'_S-D',v+'_E-P'):
            print(*[x[k]for k in ('domain','contrast','metric')],*[round(x[k]*(100 if x['metric']=='win'else 1),2)for k in ('estimate','lo','hi')])
    dest=OUT/m/(v+draw)/which;dest.mkdir(exist_ok=False,parents=True)
    files={key:write(dest/(key+'.csv'),rows)for key,rows in dict(comparisons=table,means=summary,divergence=changes,usage=usage).items()}
    pins={str(p.relative_to(ROOT)):sha(p)for p in [Path(__file__),PLAN,
        *[ROOT/f'src/{s}.py'for s in ('audit538','paths539','operate544','case543','audit514','check536')]]}
    print('done',put(dest/'receipt.json',dict(files=files,proofs=proofs,pins=pins,job=os.environ['SLURM_JOB_ID'])))
if __name__=='__main__':
    os.umask(0o077);evaluate(*sys.argv[1:])
