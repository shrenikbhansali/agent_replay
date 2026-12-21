"""Evaluate changes in choice caused by the assigned pairing of prompt and role."""
import sqlite3,sys,os,itertools,collections,functools
import trend564 as tr
import couple696 as src
from trend564 import ROOT,Path,hx,put,sha,load,write,np
from couple696 import held,data,lib,fit
OUT=ROOT/'results/program/697'
@functools.lru_cache(None)
def metadata(order):
    codes=src.names(order,6)
    _,mem,_=fit.state(order,5)
    keys={};views={}
    for i in range(6):
        for case in held.public(order,i)[32:]:
            k=case['case']
            assert k not in keys
            keys[k]=i
            shown=src.display(codes,mem,case['q'])
            views[k]={u:[codes.index(v)for v in z]for u,z in shown.items()}
    return codes,keys,views
def read(b,o,c,desc,meta,checks):
    a=src.config('olmo'+b,o,c)
    logs,bills,digest=src.access(a)
    meta[o+c]=digest
    codes,keys,views=metadata(o)
    rows=[];cost=[]
    for i,(block,bill)in enumerate(zip(logs,bills,strict=True)):
        bank=fit.state(o,i)[0]
        z=bill['train']
        for f in ('slots','old','steps','outputs','feed','inventory','memory','sequence','unique'):
            assert checks.setdefault((o,i,f),z[f])==z[f]
        if c in 'BEHR':
            for f in ('menus','inputs'):
                assert checks.setdefault((o,i,f),z[f])==z[f]
        for f in ('data','index'):
            assert checks.setdefault((o,i,f),bill['ask'][f])==bill['ask'][f]
        details={k:v for k,v in z.items()if k not in ('order','pairs','names')}
        cost.append(dict(model=b,order=o,cell=c,stage=i+1,**details))
        assert set(block['routes'])=={k for k,v in keys.items()if v==i or i==5}
        for k,paths in block['routes'].items():
            truth=lib.audit.triple(desc[k]);target=keys[k]
            assert set(paths)==(set(views[k])if i==5 else {'full'})
            p={j:block['proposals'][v]for j,v in paths.items()}
            out={j:lib.decode(v['text'],bank)for j,v in p.items()}
            choices={j:codes.index(v['code'])for j,v in out.items()}
            for label,item in out.items():
                pred=choices[label];answer=lib.label(item)
                assert (answer[0]==truth[0])==(pred==target)
                key=label.startswith('m')
                roster=views[k][label]if i==5 else list(range(i+1))
                first=int(label[1:])if key else -1
                last=(first+2)%6 if key else -1
                inside=target in roster
                if key:assert sorted(roster)==sorted((first+p)%6 for p in range(3))
                middle=key and first==(target-1)%6
                assert middle==(key and inside and target not in (first,last))
                rows.append(dict(model=b,order=o,cell=c,stage=i+1,case=k,room=desc[k]['room'],flag=truth[0],target=target,
                       view=label,shown=''.join(str(y)for y in roster),choice=pred,covered=int(inside),follows=int(pred in roster),
                       start=int(pred==first),stop=int(pred==last),signed=int(pred==first)-int(pred==last),
                       skill=int(pred==target),call=int(tuple(answer)==tuple(truth)),change=int(pred!=choices['full']),
                       different=int(p[label]['text']!=p['full']['text']),inputs=p[label]['inputs'],outputs=p[label]['outputs']))
    return rows,cost
METRICS=('start','stop','signed','skill','call','change','different','covered','follows','inputs','outputs')
def analyze(b,orders,cells,rows):
    groups=collections.defaultdict(dict)
    for z in rows:
        key=z['cell'],z['order'],z['case']
        def add(label):groups[label].setdefault(key,[]).append(z)
        j=z['view'];t=z['target']
        if z['stage']==1+t and j=='full':add('arrive')
        if z['stage']<6:continue
        if j.startswith('m'):
            if z['covered']:add('eligible')
            else:add('missing')
            if int(j[1:])==(t-1)%6:add('middle')
        else:add(j)
    keys=sorted((o,k)for c,o,k in groups['full'] if c==cells[0])
    identifiers=[groups['full'][cells[0],o,k][0]for o,k in keys]
    assert len(keys)==504*len(orders)and len(set(k for o,k in keys))==504
    rooms=[z['room']for z in identifiers]
    w,jack=tr.plan(rooms,10697)
    flags=np.array([z['flag']for z in identifiers])
    assert len(set(flags))==6
    drop=np.array([flags!=f for f in sorted(set(flags))],dtype=float);drop/=drop.sum(1,keepdims=True)
    curriculum=np.array([o for o,k in keys]);summary=[];effects=[];values={}
    for label,blocks in groups.items():
        count=3 if label in ('eligible','missing')else 1
        for c in cells:
            assert all(len(blocks[c,o,k])==count for o,k in keys)
            items=[blocks[c,o,k]for o,k in keys]
            arr=np.asarray([[[z[f]for f in METRICS]for z in seq]for seq in items],dtype=float).mean(1)
            vary=np.asarray([len({z['choice']for z in seq})>1 for seq in items],dtype=float)
            arr=np.column_stack([arr,vary])
            assert arr.shape==(len(keys),len(METRICS)+1)
            values[label,c]=arr
            for ord in ['all',*orders]:
                chunk=arr if ord=='all'else arr[curriculum==ord]
                summary.append(dict(model=b,view=label,cell=c,order=ord,n=len(chunk),rooms=len(set(rooms)),per=count,
                                    **dict(zip((*METRICS,'varies'),chunk.mean(0)))))
    def compare(name,contrast,x):
        lo,hi=np.quantile(w@x,[.025,.975],axis=0);byroom=jack@x;byflag=drop@x
        for col,field in enumerate((*METRICS,'varies')):
            effects.append(dict(model=b,view=name,contrast=contrast,metric=field,n=len(keys),delta=x[:,col].mean(),
                 lo=lo[col],hi=hi[col],min_room=byroom[:,col].min(),max_room=byroom[:,col].max(),
                 min_flag=byflag[:,col].min(),max_flag=byflag[:,col].max(),
                 **{'order'+o:x[curriculum==o,col].mean()for o in orders}))
    compare('middle','half(B-E)',.5*(values['middle','B']-values['middle','E']))
    for first,last in [('B','E'),('H','R'),('H','F'),('H','N'),('F','A'),('F','N'),('H','B'),('H','E'),('R','F')]:
        if first in cells and last in cells:
            for v in groups:compare(v,first+'-'+last,values[v,first]-values[v,last])
    for c in cells:
        for v in ('eligible','reverse','rank','omit'):compare(v+'-full',c,values[v,c]-values['full',c])
    return summary,effects
def main(b,orders,cells):
    assert b in ('7','1') and orders in ('1','123')and cells in ('BE','BEHR',src.CELLS)
    _,d=lib.audit.enrolled()
    cases=[];fees=[];meta={};checks={}
    for o,c in itertools.product(orders,cells):
        r,f=read(b,o,c,d,meta,checks)
        cases.extend(r);fees.extend(f)
        print('read',o,c,len(r),flush=True)
    summary,effects=analyze(b,orders,cells,cases)
    dest=OUT/b/orders/cells;dest.mkdir(exist_ok=False,parents=True)
    files={k:write(dest/(k+'.csv'),v)for k,v in dict(summary=summary,effects=effects,fees=fees,cases=cases).items()}
    print('verified',put(dest/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],sources=meta,files=files,
          resamples=tr.K,code={p.name:sha(p)for p in map(Path,[__file__,tr.__file__])})))
if __name__=='__main__':
    os.umask(0o077);main(*sys.argv[1:])

