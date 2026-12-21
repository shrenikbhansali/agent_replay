"""Answer only from parsed live text and the two generated answer strings."""
from cl_world_report import *
def parse(text):
    title,tail=text.split('\nBulletin:\n',1)
    raw,question=tail.split('\nQuestion: ',1)
    keys=[];vals=[]
    if raw!='(none)':
        for line in raw.split('\n'):
            k,v=line.rsplit(' = ',1);keys.append(k);vals.append(v)
        assert len(keys)==len(set(keys))==4 and len(set(vals))==4
    q,role=question.rsplit('\nEdition: ',1)
    role=role.removesuffix('. Answer:')
    assert role in ('archive','live')
    return q,role,keys,vals
def resolve(rows,a,b):
    outputs=defaultdict(list)
    assert len(rows)==len(a)==len(b)
    for i,(r,u,v)in enumerate(zip(rows,a,b)):
        q,role,keys,values=parse(r['text'])
        blank=i-i%5
        q0,role0,k0,v0=parse(rows[blank]['text'])
        assert q0==q and role0=='live'and not k0
        # The blank version is produced by removing the board and requesting the ordinary answer.
        # q remains identical, no future information. No answer comparisons across the evaluated worlds.
        first=a[blank]
        latest=b[blank]
        use=any(norm(u)==norm(y)for y in values)
        outputs['warm'].append(u);outputs['post'].append(v)
        outputs['source_with_list'].append(u if keys else latest)
        outputs['change'].append(u if keys and norm(first)!=norm(u)else latest)
        outputs['copy'].append(u if use else latest)
        outputs['copy_review'].append(u if use and role=='live'else latest)
        outputs['post_copy'].append(v if any(norm(v)==norm(y)for y in values)else latest)
    return dict(outputs)
def collect(model='olmo1',seeds=SEEDS):
    reportdir=DEST/('resolver_direct_'+model)
    out=[];scaled=[];diff=[];details=[]
    for seed in seeds:
        for arm in ['other','empty']:
            records=[locate(model,seed,'direct',p)for p in ('warm',arm)]
            for c in COHORTS:
                rows=test(seed,c)
                p=[]
                for f in records:
                    v=read(f/'complete.json')['eval'][c]
                    path=f/('probe_'+c+'.json')
                    assert v['fp']==fp(rows)and v['sha']==sha(path)
                    p.append(read(path)['words'])
                result=resolve(rows,*p)
                fields=dict(model=model,seed=seed,history=arm,cohort=c)
                cells={}
                for name,words in result.items():
                    scores=report(rows,words)
                    for mode in ('canonical','alias'):
                        for splitname,line in scores[mode].items():
                            out.append(dict(**fields,method=name,mode=mode,split=splitname,**line))
                            cells[name,mode,splitname]=line
                    for v in by_change(assess(rows,words)):details.append(dict(**fields,method=name,**v))
                for (name,k,s),line in cells.items():
                    for ctrl in ('post','copy','source_with_list','change'):
                        if ctrl!=name:diff.append(dict(**fields,method=name,mode=k,split=s,control=ctrl,
                            **{field:u-cells[ctrl,k,s][field]for field,u in line.items()}))
    ks=list(line)
    by=['model','history','cohort','method','mode','split']
    means=list(grouped(out,by,ks,True))
    gap=list(grouped(diff,by+['control'],ks,True))
    for name,rows in [('means',means),('runs',out),('diff',gap),('paired',diff),('revision',details)]:save(reportdir/f'{name}.csv',rows)
    for v in means:
        if v['history']=='other'and v['mode']=='canonical'and(v['split']=='seen'or v['cohort']=='new'):
            print(v['cohort'],v['split'],v['method'],*(round(100*v[k],1)for k in ('ordinary','edited','F','R','all5')))
    print('passed',len(details))
if __name__=='__main__':collect()
