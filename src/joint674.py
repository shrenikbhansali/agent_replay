"""Complete a common block of ten policies, simulating each remaining call just once."""
import sqlite3,sys,os,types,time,collections,itertools
import behave666 as pair
import measures667 as measure
from behave666 import apply,ROOT,Path,hx,sha,put,load
from measures667 import write,trend
OUT=ROOT/'results/program/674'
PACKS=(('RM','VM'),('RL','VL'),('RX','VX'),('VS','VP','VT','VA'))
def config(m,order,*keys):
    a=pair.config(m,order,*keys[:2])
    assert len(keys)==10 and tuple(z.split(':')[0]for z in keys)==sum(PACKS,())
    a.fits=dict(z.split(':')for z in keys)
    a.label='all'
    return a
def pieces(a):
    return [pair.config(a.m,a.order,*(k+':'+a.fits[k]for k in variants))for variants in PACKS]
def pin(a):
    pins=pair.pin(pieces(a)[0])
    for p in map(Path,[__file__,pair.__file__,measure.__file__,trend.__file__]):
        pins['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return pins
def dest(a):return OUT/a.m/a.order
def view(fn,**extra):
    return types.FunctionType(fn.__code__,dict(fn.__globals__,**extra),fn.__name__,fn.__defaults__,fn.__closure__)
def access(a):
    first,*packs=pieces(a)
    combined,cache,proof=pair.checked(first)
    prior=dict(reuse=proof)
    assert set(cache)==set(combined['calls'])
    for p in packs:
        other,ref=pair.tests(p)
        prior[p.label]=ref
        for k in ('routes','examples','actors','keys','qs','where','questions'):
            assert other[k]==combined[k]
        for k in ('msgs','trials'):
            assert not set(other[k])&set(combined[k])
            combined[k].update(other[k])
        for i,block in other['batch'].items():
            for k,row in block.items():
                assert k==hx([i,row['case'],row['form']])
                assert combined['calls'].setdefault(k,row)==row
                assert combined['batch'][i].setdefault(k,row)==row
    assert len(combined['msgs'])==len(combined['trials'])==60
    keep={k:v for k,v in combined['calls'].items()if k not in cache}
    batch={i:{k:v for k,v in table.items()if k in keep}for i,table in combined['batch'].items()}
    assert sum(map(len,batch.values()))==len(keep)>0
    pending=dict(combined,batch=batch,calls=keep)
    prior.update(active=hx(keep),total=hx(combined['calls']),paths=hx(combined['trials']))
    return pending,prior,combined,cache
def tests(a):return access(a)[:2]
def checked(a):
    d=dest(a);q=d/'checked.json';data=load(q)
    path=d/data['origin'];z=load(path/'sealed.json')
    assert data['seal']==sha(path/'sealed.json')and z['job']==data['origin']and z['pins']==pin(a)
    assert z['args']==vars(a)and z['paths']==sha(path/'paths.json')
    todo,refs,full,cache=access(a)
    assert z['refs']==refs
    new=load(path/'paths.json')
    assert set(new)==set(todo['calls'])and not set(cache)&set(new)
    cache.update(new)
    assert set(cache)==set(full['calls'])
    return full,cache,sha(q)
def compute(a):
    fetch=view(measure.fetch,run=types.SimpleNamespace(checked=checked))
    rows,refs=fetch(a,'fixed')
    docs=measure.summarize(a,rows,'fixed')
    loc=dest(a)/'fixed'
    loc.mkdir(exist_ok=False,parents=True)
    files={k:write(loc/(k+'.csv'),v)for k,v in docs.items()}
    for subset in ('repeat','new','end'):
        for t in ('plain','live'):
            print(subset,t,{r['variant']:r['win']for r in docs['summary']if r['group']==subset and r['tag']==t},flush=True)
    print('scored',put(loc/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],files=files,args=vars(a),refs=refs,pins=pin(a),resamples=trend.K)))
def main(mode,*args):
    if mode=='grade':compute(config(*args));return
    run=view(pair.run,config=config,pin=pin,dest=dest,tests=tests)
    run(mode,*args)
    if mode=='verify':compute(config(*args[1:]))
if __name__=='__main__':
    os.umask(0o077);main(*sys.argv[1:])
