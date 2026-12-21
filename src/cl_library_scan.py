"""Check license-pinned, declarative Python signature coverage. Never execute dataset code."""
from cl_delta import *
from collections import defaultdict,Counter
import sys,re,ast
sys.path.insert(0,str(ROOT/'.parquet'))
import pyarrow.parquet as pq
BASE=ROOT/'external/cl-data/libevo'
cfg=json.loads((ROOT/'env/libevo.json').read_text())
LIBS=['numpy','scipy','torch']
def load(lib,task):
    src=sorted(BASE.glob(lib+'__'+task+'/*.parquet'))
    assert src
    for path in src:
        meta,=[r for r in cfg['files']if r['rfilename']==str(path.relative_to(BASE))]
        assert sha(path)==meta['lfs']['sha256']
        for batch in pq.ParquetFile(path).iter_batches(2048):yield from batch.to_pylist()
def parse(api,s):
    if not s or not s.startswith(api+'(')or len(s)>2000 or not s.endswith(')'):return
    try:tree=ast.parse('def f'+s[len(api):]+':\n pass')
    except (SyntaxError,ValueError,RecursionError):return
    if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef):return
    x=tree.body[0].args
    out=[]
    pos=x.posonlyargs+x.args
    for i,(a,b)in enumerate(zip(pos+x.kwonlyargs,[None]*(len(pos)-len(x.defaults))+x.defaults+x.kw_defaults)):
        if a.arg=='self' or a.arg=='cls':continue
        place='only'if i<len(x.posonlyargs)else('kw'if i>=len(pos)else 'either')
        out.append((a.arg,place,ast.unparse(b)if b is not None else '<required>'))
    return tuple(out)
def natural(v):
    return tuple(int(x)for x in v.split('.'))
def db(lib):
    specs=defaultdict(dict);stat=Counter();nonparse=[]
    cards={r['api']:r for r in load(lib,'api_dictionary')}
    for r in load(lib,'benchmark_t3'):
        api=r['api'];v=r['version'];raw=r['gt_signature']
        stat['rows']+=1
        z=parse(api,raw)
        if z is None:stat['unparsed']+=1;continue
        if not z:stat['empty']+=1;continue
        if v in specs[api]and specs[api][v]!=z:stat['duplicate']+=1
        specs[api][v]=z
    return cards,specs,stat
def changes(a,b):
    x=[r[0]for r in a];y=[r[0]for r in b]
    add=[k for k in y if k not in x];remove=[k for k in x if k not in y]
    shift=[k for k in y if k in x and b[y.index(k)][1]!=a[x.index(k)][1]]
    change=[k for k in y if k in x and b[y.index(k)][2]!=a[x.index(k)][2]]
    perm=[k for k in x if k in y]!=[k for k in y if k in x]
    return dict(add=add,remove=remove,shift=shift,change=change,perm=perm)
def count(lib):
    cards,specs,stat=db(lib)
    print(lib,len(cards),len(specs),stat)
    cohorts=defaultdict(set);types=Counter();examples={};transitions=Counter()
    for key,val in specs.items():
        order=sorted(val,key=natural)
        for i in range(len(order)-1):
            a,b=order[i:i+2]
            before=val[a];after=val[b]
            if before==after:continue
            ch=changes(before,after);ops=tuple(k for k,v in ch.items()if v)
            simple=len(ops)==1 and ops!=('perm',)and len(ch[ops[0]])==1
            if simple:
                categories=['one_'+ops[0]]
            else:categories=[]
            if [x[0]for x in before]!=[x[0]for x in after]:categories+=['new_names']
            types[ops]+=1
            for t in ['any',*ops,*categories]:
                cohorts[t].add(key);transitions[a,b]+=int(t=='any')
                examples.setdefault(t,(key,a,b,ch))
    print('changed', {k:len(v)for k,v in cohorts.items()},'transitions',transitions)
    print('sample',[(x,examples[x][0],examples[x][1],examples[x][2])for x in sorted(examples)if x.startswith('one')])
    print('types',types.most_common(8))
if __name__=='__main__':
    for lib in LIBS:count(lib)
