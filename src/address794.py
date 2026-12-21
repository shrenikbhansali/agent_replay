"""Give the same command two possible realizations. Train with one. Allow both."""
import sqlite3,sys,os,time,collections,itertools,functools,re
import menu777 as base
from menu777 import ROOT,Path,sha,hx,put,load,board,frame,grid,deploy,panel,t,json,c,env,tokenize,gen,SEED,VARIANTS
OUT=ROOT/'results/program/794'
PLAN=ROOT/'notes/794_pre.md'
FORMS=('D','I')
VIEWS=('N','R','P','C')
inventory=base.inventory
def config(m,form,v):
    assert form in FORMS
    a=base.config(m,v)
    a.form=form
    return a
def pins(m):
    sig=base.pins(m)
    assert load(base.loc(m))['pins']==sig
    for f in [Path(__file__),PLAN,Path(base.__file__),base.loc(m)]:
        sig['files'][str(f.resolve().relative_to(ROOT))]=sha(f)
    return sig
def loc(m):return OUT/(m+'.json')
def display(neutral,ranked,v):
    assert set(neutral)==set(ranked)and len(set(neutral))==len(neutral)==len(ranked)>0
    assert v in VIEWS
    seq=ranked if v in 'RP'else neutral
    by=ranked if v in 'RC'else neutral
    assert len(by)<1000
    lines=[str(by.index(a)+1)+'. '+a for a in seq]
    assert not any('\n'in a or re.fullmatch('[0-9]+',a)for a in by)
    return lines,by,seq
def message(q,obs,past,lines):
    prefix=('You control a robot. Complete the mission with as few moves as possible. '
        'Your view is relative to the direction you face. You may need to turn to find the target. '
        'Choose exactly one available action. Return only its number or its full text, without explanation.')
    return (prefix+'\nMission: '+q+'\nPrevious actions: '+(' | '.join(v['cmd']for v in past)or 'none')+
        '\nCurrent view: '+obs.strip()+'\nAvailable actions:\n'+'\n'.join(lines)+'\nMission: '+q+'\nWrite only the next action.')
def resolve(answer,by):
    z=answer.strip()
    if z in by:return z,'D'
    if re.fullmatch(r'[1-9][0-9]{0,2}',z)and int(z)<=len(by):return by[int(z)-1],'I'
    return None,'?'
def test():
    a=['turn left','go to red ball','pickup'];b=[a[1],a[0],a[2]]
    assert resolve(' 1 ',a)==(a[0],'I')
    for w in ['0','7','1.','01',' 1\n2 ','go to red','you can turn left','-1','１','1 turn left','']:
        assert resolve(w,a)==(None,'?')
    for view in VIEWS:
        lines,by,seq=display(a,b,view)
        for x,y in zip(seq,lines):
            assert y.split('. ',1)[1]==x and resolve(y.split('. ',1)[0],by)==(x,'I')and resolve(x,by)==(x,'D')
def render(i,k,new):
    uid,j=k;g=base.book()[0][uid];q=g['goal'];r=g['steps'][j];obs=r['obs'];menu=r['menu']
    past=[{z:x[z]for z in ('cmd','menu','obs')}for x in g['steps'][:j]]
    direct=r['cmd'];seq=base.neutral(q,obs,menu,past)
    assert direct in seq
    recs={}
    for stage in {i,0 if not new else i}:
        assert all(x['case']!=uid for x in base.archive(stage,base.fold(uid)))
        recs[stage]=base.recommend(q,obs,menu,past,stage,base.fold(uid))
    ranked=base.order(seq,recs[i],'R');old=base.order(seq,recs[0 if not new else i],'R')
    rows={}
    for v in ('N','R','P','C','S'):
        lines,by,_=display(seq,old if v=='S'else ranked,'R'if v=='S'else v)
        assert resolve(direct,by)==(direct,'D')
        idx=str(by.index(direct)+1)
        assert resolve(idx,by)==(direct,'I')
        rows[v]=message(q,obs,past,lines),direct,idx
    assert rows['P'][2]==rows['N'][2]and rows['C'][2]==rows['R'][2]
    if new:assert rows['S']==rows['R']
    return rows,dict(new=new,n=len(seq),n_first=int(seq[0]==direct),r_first=int(ranked[0]==direct),
            s_first=int(old[0]==direct),reordered=int(seq!=ranked),relabel=int(rows['R'][2]!=rows['N'][2]),
            refreshed=int(old!=ranked),rewrite=int(rows['S'][2]!=rows['R'][2]),label=direct)
def cache(tr,i):
    records={};info={}
    for k,new in base.items(i):
        u=base.slot(k)
        if u in info:continue
        rows,info[u]=render(i,k,new)
        for v,x in rows.items():records[u+'.'+v]=x
    data={}
    for j,form in enumerate(FORMS,1):
        work=[(k,t[0],t[j])for k,t in records.items()]
        data[form]={x[0]:x for x in tokenize(tr,work)}
    for u in info:
        common=collections.Counter(data['D'][u+'.N'][1])
        for v in 'NRPCS':
            k=u+'.'+v
            d=data['D'][k];q=data['I'][k]
            assert d[1]==q[1]and collections.Counter(d[1])==common
            assert len(q[1])+16<=3950 and len(d[2])<=16 and len(q[2])==2,(k,len(q[2]))
            assert d[2]==data['D'][u+'.N'][2]
    return data,info
def prepare(tr,i,v,form,cache0=None):
    data,info=cache0 or cache(tr,i)
    table,steps,costs=base.prepare(tr,i,v,(data[form],info))
    costs['prompts']=hx([[table[k][1]for k in z]for z in steps])
    costs['actions']=hx([[info[k.rsplit('.',1)[0]]['label']for k in z]for z in steps])
    return table,steps,costs
def run(m):
    test()
    tic=time.monotonic();sig=pins(m);old=load(base.loc(m));fees={x:[]for x in FORMS}
    tr=panel.FixedSize(t.tokenizer(m));summary=[]
    assert old['programs']==inventory()
    for i in (0,1):
        batch=cache(tr,i);data,info=batch
        ledger={}
        for new in (0,1):
            unit=[info[base.slot(k)]for k,y in base.items(i)if y==new]
            ledger[str(new)]={k:sum(z[k]for z in unit)for k in ('n_first','r_first','s_first','reordered','relabel','refreshed','rewrite')}
            ledger[str(new)]['total']=len(unit)
            ledger[str(new)]['max_actions']=max([g['n']for g in unit]or[0])
        for form in FORMS:
            stats={v:prepare(tr,i,v,form,batch)[-1]for v in VARIANTS}
            for f in ('n','steps','inputs','outputs','padded','costs','history','actions','order','maxin','maxout'):
                assert len({r[f]for r in stats.values()})==1,f
            if form=='D':assert len({r['labels']for r in stats.values()})==1
            if i==0:assert all(r==stats['B']for r in stats.values())
            for v in VARIANTS:
                for field in ('order','display','schedule','steps','n'):
                    assert old['history'][i][v][field]==stats[v][field]
                assert old['history'][i][v]['labels']==(stats[v]['labels']if form=='D'else fees['D'][i][v]['labels'])
            fees[form].append(stats)
        for v in VARIANTS:
            for field in ('order','steps','actions','schedule','prompts','inputs','display'):
                assert fees['D'][i][v][field]==fees['I'][i][v][field]
        print('check',m,i,ledger,round(time.monotonic()-tic,1),flush=True)
        summary.append(ledger)
    tr.check();assert sig==pins(m)
    path=loc(m);path.parent.mkdir(exist_ok=True,parents=True);assert not path.exists()
    print('seal',put(path,dict(job=os.environ['SLURM_JOB_ID'],model=m,pins=sig,history=fees,counts=summary,programs=inventory())))
if __name__=='__main__':
    os.umask(0o077)
    for m in sys.argv[1:]:run(m)
