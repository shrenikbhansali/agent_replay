"""Human and template assignments for unchanged policies. One episode per case and language."""
import sqlite3,os,sys,collections,itertools
import arguments592 as info
import trend564 as trend
from arguments592 import ROOT,Path,hx,sha,load,put,lang,wording,lessons,field,panel,own
from trend564 import write,sheet,np
OUT=ROOT/'results/program/638'
DOC=ROOT/'notes/591_pre.md'
METRICS=('win','at15','steps','invalid','calls','tokens','decode','automated','lookups','reads','case_actions','explicit','stuck')
def check(v,d,keys,p,book):
    q=d/'graded.json';z=load(q);a=panel.NS(**z['config'])
    assert v.dest(a)==d and z['file']==sha(d/'episodes.csv')
    j=z['job'];folder=v.loc(a,j)
    assert z['source']==sha(folder/'complete.json')
    doc=v.reference(folder,a,j)
    data=sheet(d/'episodes.csv')
    assert z['n']==len(data)
    subset=[r for r in data if r['domain']=='home'and r['stamp']==p]
    assert [r['case']for r in subset]==keys
    book[str(d.relative_to(ROOT))]=dict(receipt=sha(q),job=j,verified=z['verify'])
    return subset
def contrast(reg):
    for language in 'T0':
        access=lambda name:reg[language,name]
        yield language+'_warm-base',access('WP')-access('BP')
        for family in ('S','A'):
            for mode in 'DP':
                z=access(family+'U'+mode)
                yield language+'_'+family+mode+'_U-W',z-access('W'+mode)
                yield language+'_'+family+mode+'_G-U',access(family+'G'+mode)-z
                if mode=='P':yield language+'_'+family+mode+'_U-B',z-access('BP')
        for tag in ('W','SU','SG','AU','AG'):
            yield language+'_'+tag+'_D-P',access(tag+'D')-access(tag+'P')
def run(m):
    assert m in ('olmo1','olmo7')
    panel.parser.prepare()
    keys=trend.axis('home');assert len(keys)==120
    refs={};runs={}
    for short,name in [('R','--T'),('WP','--P'),('WD','--D'),('SUD','UUD'),('SGD','GGD'),('SUP','UUP'),('SGP','GGP')]:
        if short in ('SUP','SGP')and m=='olmo1':continue
        point='000'if short in ('R','WP','WD')else '666'if name[-1]=='P'else'444555666'
        size='fixed'if short=='R'else m
        d=panel.OUT/size/'bank1/I'/name/point
        runs['T',short]=check(panel,d,keys,point[-3:],refs)
    own.prepare()
    for arm in 'UG':
        folder=field.OUT/'own'/m/'bank1/I'/(arm+arm+'D')/'444555666'
        runs['T','A'+arm+'D']=check(field.panel,folder,keys,'666',refs)
    extra={}
    for l in 'T0':
        module=lang.module(l)
        for name,kind,label in [('BP','base','-P'),('R','rule','-T'),('WP','warm','-P'),('WD','warm','-D')]+[
          (x+v+u,'demo'if x=='S'else'own',v+u)for x,v,u in itertools.product('SA','UG','DP')]:
            repeat=l=='T'and name=='WP'and m=='olmo1'
            if (l,name)in runs and not repeat:continue
            d=lang.OUT/('fixed'if kind=='rule'else m)/kind/label/l
            subset=check(module,d,keys,'000'if label[0]=='-'else'666',refs)
            if repeat:
                target=runs[l,name];assert len(target)==len(subset)
                compare=['case','mission','initial',*METRICS]
                extra['anchor']={field:sum(a[field]!=b[field]for a,b in zip(subset,target))for field in compare}
            else:runs[l,name]=subset
    assert len(runs)==24
    groups,desc=info.enrolled()
    assert list(map(hx,groups['probe']))==keys
    earlier,_=info.actions('initial')
    channels={'B':[],'R':[],'W':earlier}
    for family in 'SA':
        for v in 'UG':
            games,source=info.actions('demo'if family=='S'else m[-1]+v)
            channels[family+v]=earlier+games
    records=[];summary=[];reg={}
    for (l,name),seq in runs.items():
        family=name[:-1]if name!='R'else name
        history=channels[family]
        assert not set(keys)&{r['case']for r in history}
        wins=[r for r in history if r['approved']]
        exact={lessons.norm(r['goal'])for r in history}
        meaning={info.triple(desc[r['case']])for r in history}
        success={info.triple(desc[r['case']])for r in wins}
        active=[]
        for row,key in zip(seq,keys):
            target=desc[key];goal=lessons.text(target,l)
            assert row['mission']==hx(goal)and int(row['room'])==int(target['room'])
            assert row['initial']==runs[l,'R'][keys.index(key)]['initial']
            measures={f:int(float(row[f]))for f in METRICS}
            out=dict(case=key,room=row['room'],group=target['flag'],language=l,policy=name,
                exact=int(lessons.norm(goal)in exact),intent=int(info.triple(target)in meaning),won_before=int(info.triple(target)in success),
                agreement=info.profile(target,l)['match'],**measures)
            active.append(out);records.append(out)
        table=np.array([[z[f]for f in METRICS]for z in active])
        reg[l,name]=table
        summary.append(dict(language=l,policy=name,history=len(history),approved=len(wins),n=len(active),**{
            f:sum(z[f]for z in active)for f in ('exact','intent','won_before','agreement',*METRICS)}))
    differ=dict(contrast(reg))
    for name,value in list(differ.items()):
        if name.startswith('T_'):differ['change_'+name[2:]]=differ['0_'+name[2:]]-value
    for l,name in runs:
        if l=='T':differ['human-'+name]=reg['0',name]-reg['T',name]
    rooms=[desc[k]['room']for k in keys];weights,leave=trend.plan(rooms,10638);effects=[]
    for name,gap in differ.items():
        avg=gap.mean(0);lo,hi=np.quantile(weights@gap,[.025,.975],axis=0);drop=leave@gap
        for i,f in enumerate(METRICS):
            effects.append(dict(contrast=name,metric=f,estimate=avg[i],lo=lo[i],hi=hi[i],minimum=drop[:,i].min(),maximum=drop[:,i].max(),
                      up=int((gap[:,i]>0).sum()),down=int((gap[:,i]<0).sum())))
    d=OUT/m;d.mkdir(parents=True,exist_ok=False)
    tables={'summary':summary,'cases':records,'effects':effects}
    files={k:write(d/(k+'.csv'),v)for k,v in tables.items()}
    print('verified',put(d/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],model=m,files=files,refs=refs,extra=extra,
      code={k.name:sha(k)for k in (Path(__file__),Path(lang.__file__),Path(info.__file__),Path(trend.__file__),DOC)},cases=hx(keys))))
if __name__=='__main__':
    os.umask(0o077);run(sys.argv[1])
