"""Paired room-clustered syntax, rehearsal source and instruction-variant contrasts."""
import sqlite3,sys,os,csv,itertools
import score603 as score
import syntax605 as syntax
from score603 import ROOT,Path,hx,load,put,sha,data,lib,ask,np,write,trend
OUT=ROOT/'results/program/610'
DECODERS={'open':score.OUT,'syntax':syntax.OUT/'measure'}
LOGS={'open':ask.OUT,'syntax':syntax.OUT/'predict'}
PAIRS=('DT','DW','WB','UG','DU','DG','UW','GW','TB')
SKILLS=('routine','obj','place','args','joint')
def read(m,fit,l,d,mode):
    a=ask.config(m,fit,l)
    p=DECODERS[d]/m/fit/l/mode
    f=p/'checked.json';c=load(f)
    assert c['code']==sha(Path(score.__file__)) and c['plan']==sha(Path(trend.__file__))and c['args']==vars(a)
    assert all(c['files'][k]==sha(p/(k+'.csv'))for k in c['files'])
    src=LOGS[d]/m/fit/l
    r=load(src/'checked.json')
    assert c['refs']['ask']==sha(src/'checked.json')and sha(src/'lines.json')==r['decoded']
    assert r['args']==vars(a)
    with (p/'cases.csv').open()as stream:
        rows=list(csv.DictReader(stream))
    lines=load(src/'lines.json')
    return rows,lines,sha(f)
def access(m,fit,mode):
    groups,desc=lib.audit.enrolled()
    keys=list(map(hx,groups['probe']))
    rooms=[desc[k]['room']for k in keys];bank=lib.verified()
    src={};z={};fields=SKILLS+(('win','at15','steps','invalid')if mode=='native'else ())
    for d,l in itertools.product(DECODERS,('0','T')):
        rows,lines,sig=read(m,fit,l,d,mode)
        src[d+l]=sig
        for name in sorted(lines):
            x=[r for r in rows if r['arm']==name and r['locator']in ('hand','parse')]
            assert [r['case']for r in x]==keys
            values=[lib.decode(lines[name][k]['text'],bank)for k in keys]
            assert all(bool(g)==bool(int(r['valid']))for g,r in zip(values,x))
            z[d,l,name]=dict(values=values,labels=np.array([[float(r[f])for f in fields]for r in x]))
    return keys,rooms,fields,src,z
def changes(z,fields):
    rows=[]
    j=fields.index('joint')
    for l,v,k in itertools.product(('0','T'),data.ALL,('0','3')):
        name=v+k;ref=z['open',l,name];new=z['syntax',l,name]
        x=ref['labels'][:,j];y=new['labels'][:,j]
        assert all(new['values'])
        ok=np.array([bool(q)for q in ref['values']])
        changed=np.array([a!=b for a,b in zip(ref['values'],new['values'])])
        win={}
        if 'win'in fields:
            q=fields.index('win');u=ref['labels'][:,q];w=new['labels'][:,q]
            win=dict(native_gain=int((w>u).sum()),native_loss=int((w<u).sum()))
        rows.append(dict(language=l,arm=name,was_valid=int(ok.sum()),changed_valid=int((ok&changed).sum()),
                         baseline=int(x.sum()),after=int(y.sum()),rescued_invalid=int((~ok&(y>x)).sum()),
                         rescued_valid=int((ok&(y>x)).sum()),lost_valid=int((y<x).sum()),**win))
    return rows
def contrasts(z):
    val=lambda d,l,v,k:z[d,l,v+k]['labels']
    for u,v in PAIRS:
        for k in '03':
            pairs={}
            for d in DECODERS:
                for l in ('0','T'):pairs[d,l]=val(d,l,u,k)-val(d,l,v,k)
                pairs[d,'gap']=pairs[d,'0']-pairs[d,'T']
            for l in ('0','T','gap'):
                for d in DECODERS:yield l,u+k+'-'+v+k,d,pairs[d,l]
                yield l,u+k+'-'+v+k,'syntax-open',pairs['syntax',l]-pairs['open',l]
    for v in data.ALL:
        for d in DECODERS:
            for l in ('0','T'):
                yield l,v+'3-'+v+'0',d,val(d,l,v,'3')-val(d,l,v,'0')
            for k in '03':
                yield 'gap',v+k,d,val(d,'0',v,k)-val(d,'T',v,k)
        for l in ('0','T'):
            for k in '03':
                yield l,v+k,'syntax-open',val('syntax',l,v,k)-val('open',l,v,k)
def main(m,fit,mode):
    assert mode in ('parse','native')
    keys,rooms,fields,src,z=access(m,fit,mode)
    weights,drop=trend.plan(rooms,score.SALT)
    stats=[]
    for lang,label,d,y in contrasts(z):
        avg=y.mean(0);lo,hi=np.quantile(weights@y,[.025,.975],axis=0);leave=drop@y
        for i,k in enumerate(fields):
            stats.append(dict(wording=lang,contrast=label,decoder=d,metric=k,estimate=avg[i],lo=lo[i],hi=hi[i],
                 omit_min=leave[:,i].min(),omit_max=leave[:,i].max()))
    p=OUT/m/fit/mode;p.mkdir(parents=True,exist_ok=False)
    print('verified',put(p/'checked.json',dict(files={k:write(p/(k+'.csv'),v)for k,v in [('changes',changes(z,fields)),('effects',stats)]},
         inputs=src,code=sha(Path(__file__)),job=os.environ['SLURM_JOB_ID'],rooms=len(set(rooms)),keys=hx(keys),K=trend.K)))
if __name__=='__main__':
    os.umask(0o077);main(*sys.argv[1:])
