"""Read-only actor generation passes, then a common receipt closing both panels."""
from board497 import ROOT,OUT,DOC,PARTS,load,sha,write,read,Path,os,sys,extend,used,tok
import trial483 as base
from trial483 import params,SEEDS
def paths():
    a=base.files()+[Path(__file__),DOC,ROOT/'notes/497_pre.md',ROOT/'src/board497.py',ROOT/'src/anchor496.py']
    assert len({p.name for p in a})==len(a)
    return a
def tag(i):return '497'+['txt','mem'][i]
def run(m,v,k,i):
    i=int(i)
    assert 0<=i<2
    base.run(tag(i),DOC,sorted(load()['pools'][i].items()),paths(),params(m,v,k))
def place(m,b):
    assert m in ('olmo7','zd')and b in ('one','all')
    return OUT/m/b
def assemble(d,raw):
    log={};actions={}
    for actor,pair in raw.items():
        assert set(pair)=={0,1}
        actions[actor]={}
        for u,info in d['turns'].items():
            x={}
            for j,opts in enumerate(PARTS):
                for kind in opts:
                    h=d['keys'][u][kind]
                    r=pair[j][h]
                    entry=d['exports'][info['prev']]if kind=='V'else None
                    orig=r['sql'];dest=extend(entry['code']if entry else None,orig)
                    x[kind]=dict(**r,program=dest,compiled=int(dest!=orig),invoked=int(used(orig)))
            actions[actor][u]=x
        log[actor]={k:dict(inp=sum(x[k]['inp']for x in actions[actor].values()),
                           out=sum(x[k]['out']for x in actions[actor].values()),
                           compiled=sum(x[k]['compiled']for x in actions[actor].values()),
                           invoked=sum(x[k]['invoked']for x in actions[actor].values()))for k in ''.join(PARTS)}
    return actions,log
def seal(m,stage,jobs):
    root=place(m,stage);assert not (root/'seal.json').exists()
    doc=load();tr=tok(m);seeds=SEEDS[:1]if stage=='one'else SEEDS
    assert len(jobs)==len(set(jobs))==4*len(seeds)
    raw={};proof=[]
    for job in jobs:
        [run]=(ROOT/'runs').glob('validated497*_'+job+'/complete.json')
        part=[i for i in range(2)if run.parent.name.startswith(f'validated{tag(i)}_')]
        assert len(part)==1
        j=part[0];a,c,z=base.check(tag(j),DOC,sorted(doc['pools'][j].items()),paths(),job,tr)
        name=a.v+str(a.k);assert a.m==m and a.k in seeds and j not in raw.setdefault(name,{})
        raw[name][j]=c;proof.append(z);print('verified',name,j,flush=True)
    assert sorted(raw)==sorted(v+str(k)for v in 'DM'for k in seeds)
    actions,log=assemble(doc,raw)
    for actor,t in log.items():
        assert all(v['inp']==doc['stats'][m][k][0]for k,v in t.items())
    print(write(root/'seal.json',dict(files=base.sources(paths()),proof=proof,actors=sorted(raw),
        costs=log,digest=write(root/'responses.json',actions))))
def locked(m,stage):return base.verify(place(m,stage),paths())
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='seal':seal(*sys.argv[2:4],sys.argv[4:])
    else:run(*sys.argv[1:])
