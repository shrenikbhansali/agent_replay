"""Check and tabulate the matched-pair ALFWorld intervention."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
def save(name,data):
    (HERE/'tables'/(name+'.tex')).write_text(''.join(' & '.join(x)+r' \\'+'\n' for x in data))
def p(v):return '%.2f'%(100*float(v))
def table(rows,item):
    d='859/A7/123/'
    raw,matched,method,eff=[rows(d+s+'.csv')for s in ('paired','orientation','means','effects')]
    def entry(t,x='full'):return item(raw,level='means',comparison=x,metric=t)
    labels=['Together','Separate','Balanced']
    cases=[]
    for h,seq in [('incoming','XYB'),('earlier','YXB')]:
        probs=[]
        for s in seq:
            z=[item(method,group=h,arm=s+q,view=e)for q,e in (('F','D'),('L','D'),('F','R'),('L','R'))]
            probs.append([float(x['win'])for x in z])
        u,v,b=probs
        truth=item(matched,group=h,order='123',release='all',comparison='full',metric='win')
        assert abs(float(truth['match'])-(u[0]+v[1]+v[2]+u[3])/4)<1e-9
        assert abs(float(truth['conflict'])-(v[0]+u[1]+u[2]+v[3])/4)<1e-9
        for i,(nm,x)in enumerate(zip(labels,probs)):
            cases.append([('New'if h=='incoming'else 'Old')if i==0 else '',nm,*map(p,x)])
    save('gameviews',cases)
    main=[]
    for label,key in [('Full','full'),('Last','one')]:
        a=entry('win',key)
        assert abs(float(a['value'])-(float(a['match'])-float(a['conflict'])))<1e-9
        main.append([label,*[p(a[k])for k in ('match','conflict','fixed','B')]])
    for h in main:h[0]='7B '+h[0]
    small=rows('859/A1/123/paired.csv')
    for label,key in [('Full','full'),('Last','one')]:
        a=item(small,level='means',comparison=key,metric='win')
        assert abs(float(a['value'])-(float(a['match'])-float(a['conflict'])))<1e-9
        main.append(['1B '+label,*[p(a[k])for k in ('match','conflict','fixed','B')]])
    save('gamehistory',main)
    detail=[]
    for metric,name in [('win','Game'),('at15','In 15 steps'),('joint','Full command'),('routine','Procedure')]:
        detail.append([name,*[p(entry(metric,t)['value'])+' ['+p(entry(metric,t)['lo'])+', '+p(entry(metric,t)['hi'])+']' for t in ('full','one')]])
    save('gameendpoints',detail)
    vals=[]
    for release in '23456':
        def mean(t,s):
            entries=[x for x in raw if x['level']=='release'and x['metric']=='win'and x['release']==release and x['comparison']==t]
            assert len(entries)==3 and min(float(x['value'])for x in entries)>0 if t=='full'else len(entries)==3
            return p(sum(float(x[s])for x in entries)/3)
        vals.append([release,*[mean('full',s)for s in ('match','conflict','value')],mean('one','value'),mean('full','B')])
    save('gametime',vals)
    for g,v,am in [('incoming','D','16.51'),('earlier','D','21.32'),('incoming','R','0.08'),('earlier','R','0.44')]:
        assert p(item(eff,group=g,view=v,contrast='B-full',metric='win')['value'])==am
    choose=[x for x in rows('872/olmo7/means.csv')if x['kind']=='O'and x['part']=='all']
    options=[]
    for label,k in [('Fair coin','coin'),('Larger maximum','maximum'),('Larger gap','gap'),('Larger raw probability','raw'),
                    ('Lower entropy','entropy'),('Placeholder correction','cc'),('Archive correction','practice'),('Population correction','marginal')]:
        options.append([label,p(item(choose,rule=k)['value']),p(item(choose,rule='Bcoin'if k=='coin'else'B.'+k)['value'])])
    save('chooseorder',options)
    choice=[]
    for m,label in [('olmo1','OLMo 1B'),('olmo7','OLMo 7B'),('olmo13','OLMo 13B'),('zd','Zephyr 7B')]:
        def panel(s):
            return [x for x in rows('872/'+m+'/'+s+'.csv')if x['kind']=='O' and x['part']=='all']
        scores,diff=panel('means'),panel('effects')
        v=item(diff,rule='archive',baseline='entropy')
        def success(k):return float(item(scores,rule=k)['value'])
        assert abs(success('archive')-success('entropy')-float(v['value']))<1e-10
        t=item(diff,rule='B.entropy',baseline='archive')
        assert float(t['lo'])<0<float(t['hi'])
        choice.append([label,*[p(success(k)) for k in ('archive','entropy','marginal','B.entropy')],
                      r'$%s\ [%s,%s]$'%tuple(p(v[k])for k in ('value','lo','hi'))])
    save('acrossorder',choice)
    requests=[]
    for d,label,fit in [('ste','STE','BE'),('home','ALFWorld','VX'),('service','Dialogue','B')]:
        x='875/'+d+'/olmo7/'
        a=dict(pre='50',order='all',quota='25',fit=fit)
        scores=rows(x+'means.csv')
        t=[p(item(scores,**a,clock=c,priority=z)['estimate'])for c,z in
               [('proportional','uniform'),('early','uniform'),('early','recent')]]
        r=item(rows(x+'paired.csv'),**a,clock='early',priority='recent',base=fit,cap='25',schedule='early',rank='uniform')
        requests.append([label,*t,p(r['estimate'])+' ['+p(r['lo'])+', '+p(r['hi'])+']'])
    save('requests',requests)
    policies=[]
    for size in '71':
        d='853/olmo'+size+'/'
        totals=rows(d+'costs.csv')
        assert len(totals)==15 and set((z['steps'],z['inputs'],z['outputs'])for z in totals)=={('264','1148052','66834')}
        agg=[z for z in rows(d+'means.csv')if z['part']=='earlier'and z['subset']=='all'and z['view']=='mean'and z['metric']=='joint']
        for label,arm in [('Tool','S'),('Record','C'),('Opposite','P'),('Fresh','R'),('Alternate','T')]:
            t=[p(item(agg,block=h,policy=arm,retrieval=r)['value'])for r,h in [('W','1'),('W','2'),('W','3'),('W','mean'),('E','mean')]]
            policies.append([size+'B',label,*t])
        if size=='7':policies.append([r'\midrule'])
    # Write rule separators as TeX directives without a row break.
    (HERE/'tables'/'schedules.tex').write_text(''.join(x[0]+'\n' if len(x)==1 else ' & '.join(x)+r' \\'+'\n' for x in policies))
