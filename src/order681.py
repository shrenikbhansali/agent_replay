"""Room-paired effects across two dispersed instruction schedules and their matched controls."""
import sqlite3,sys,os,collections,itertools
import trend564 as trend
from trend564 import ROOT,Path,hx,sha,put,load,write,sheet,np
OUT=ROOT/'results/program/681'
MEASURES='win joint routine item place inputs outputs seen selfread stored composition verbatim copy correct_demo at15 steps invalid falsewin missed'.split()
def data():
    rows=[];refs={};charges=[]
    for o,l in itertools.product('45','DGS'):
        k=o+l;where=ROOT/'results/program/673'/k
        p=where/'checked.json';z=load(p)
        refs[k]=sha(p)
        assert z['game']==sha(ROOT/'results/program/672'/k/'checked.json')
        for v,d in z['files'].items():assert d==sha(where/(v+'.csv'))
        records=sheet(where/'cases.csv')
        assert len(records)==792*12
        for r in records:
            assert r['stream']==k and r['order']==o and r['layout']==l
            for f in MEASURES:r[f]=int(r[f])
            rows.append(dict(r,arm=r['practice']+r['read']))
        for b in '71':
            done={}
            for v in 'ML':
                path=ROOT/'results/program/671'/('olmo'+b)/k/v/'checked.json'
                refs[k+b+v]=sha(path)
                proof=load(path);j=proof['job']
                seal=ROOT/'runs'/('_'.join(['online671','olmo'+b,k,v,j]))/'sealed.json'
                assert sha(seal)==proof['digest']
                costs=load(seal)['bills']
                assert len(costs)==24
                for i,bill in enumerate(costs):
                    s=bill['train'];assert s['slots']==16+16*(i>0)
                    sig={a:s[a]for a in ('feed','slots','old','valid','trials','bank','memory','outputs','steps')}
                    assert done.setdefault(i,sig)==sig
                    charges.append(dict(stream=k,size=b,policy=v,batch=i+1,job=j,**{c:s[c]for c in
                         ('slots','old','valid','trials','steps','inputs','outputs','padded','feed','memory')}))
    return rows,refs,charges
def collect(r):
    t=r['status']
    if t=='new':
        return ['new','familiar'if r['composition']else 'unseen']
    if t=='first':return ['stream','first']
    assert t=='repeat'
    return ['stream','repeat','literal'if r['verbatim']else 'paraphrase']
def cell(table):
    keys=sorted(next(iter(table.values())))
    assert keys and len(table)==6
    rooms=[table['MO'][k]['room']for k in keys]
    trials=[table['MO'][k]['case']for k in keys]
    base=dict(n=len(keys),trials=len(set(trials)),rooms=len(set(rooms)))
    x={}
    for arm,by in table.items():
        assert sorted(by)==keys
        assert rooms==[by[k]['room']for k in keys]and trials==[by[k]['case']for k in keys]
        x[arm]=np.array([[by[k][f]for f in MEASURES]for k in keys])
    assert np.array_equal(x['LL'][:,MEASURES.index('selfread')],x['ML'][:,MEASURES.index('selfread')])
    return base,x,keys,rooms
def differences(answers):
    out={}
    for item in ('LL MO','LO MO','LL ML','LL LO','ML MO','LL LH','ML MH','LH LO','MH MO','LH MO','LH MH'):
        a,b=item.split()
        out[a+'-'+b]=answers[a]-answers[b]
    out['interaction']=out['LL-LO']-out['ML-MO']
    return out
def paired(rooms,contrast,base):
    out=[]
    mat=np.stack(list(contrast.values()),axis=1);avg=mat.mean(0)
    if len(set(rooms))>=4:
        w,leave=trend.plan(rooms,10681)
        lo,hi=np.quantile(w@mat,[.025,.975],axis=0)
    else:lo=hi=['']*mat.shape[1]
    for j,name in enumerate(contrast):
        v=mat[:,j]
        out.append(dict(**base,contrast=name,estimate=avg[j],lo=lo[j],hi=hi[j],up=int((v>0).sum()),down=int((v<0).sum())))
    return out
def run():
    rows,refs,budgets=data()
    tables=collections.defaultdict(lambda:collections.defaultdict(dict))
    summaries=[];effects=[];spaced=[];validity=[];new={}
    for x in rows:
        for g in collect(x):
            cellref=tables[x['size'],x['layout'],g][x['arm']]
            k=x['order'],x['request']
            assert k not in cellref
            cellref[k]=x
    for (b,l,g),table in sorted(tables.items()):
        base,arr,keys,rooms=cell(table)
        base.update(size=b,layout=l,group=g)
        if g in ('new','stream'):
            assert len(keys)==(1008 if g=='new'else 576)
            if g=='new':assert all(table['MO'][k]['seen']==0 for k in keys)
        for arm,vals in arr.items():
            summaries.append(dict(**base,arm=arm,**dict(zip(MEASURES,map(int,vals.sum(0))))))
        wins={k:v[:,0]for k,v in arr.items()}
        edits=differences(wins)
        effects.extend(paired(rooms,edits,base))
        cited=arr['LL'][:,MEASURES.index('selfread')].astype(bool)
        assert np.all(edits['LL-LH'][~cited]==0)and np.all(edits['ML-MH'][~cited]==0)
        if g=='repeat'and cited.any():
            sub=[r for r,c in zip(rooms,cited)if c]
            detail=dict(base,group='repeat_read',n=int(cited.sum()),rooms=len(set(sub)),
              trials=len({table['MO'][k]['case']for k,c in zip(keys,cited)if c}))
            effects.extend(paired(sub,{k:edits[k][cited]for k in ['LL-LH','ML-MH']},detail))
        if g=='new':new[b,l]=(keys,rooms,wins,base)
        if g in ('new','stream','first','repeat'):
            validity.append(dict(size=b,layout=l,group=g,n=len(keys),old=int(arr['LL'][:,MEASURES.index('seen')].sum()),
                          cited=int(cited.sum()),**{name:int(v.sum())for name,v in wins.items()}))
    for b in '17':
        for a,l in (('D','G'),('D','S'),('S','G')):
            k,r,w,base=new[b,a];key,rooms,other,_=new[b,l]
            assert k==key and rooms==r
            diff={arm:w[arm]-other[arm]for arm in ('MO','LL','LO','ML')}
            diff.update({'interaction '+name:differences(w)[name]-differences(other)[name]for name in ['LL-MO','LL-LO','ML-MO']})
            spaced.extend(paired(r,diff,dict(base,layout=a+'-'+l)))
    print(*validity,sep='\n')
    OUT.mkdir(exist_ok=False,parents=True)
    print('verified',put(OUT/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],resamples=trend.K,refs=refs,
          code={p.name:sha(p)for p in map(Path,[__file__,trend.__file__])},files={k:write(OUT/(k+'.csv'),v)for k,v in
          dict(summary=summaries,counts=validity,effects=effects,spacing=spaced,practice=budgets).items()})))
if __name__=='__main__':
    os.umask(0o077);run()
