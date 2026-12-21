"""Derive version-adjacent parameter additions without reading or executing repository code."""
from cl_library_scan import *
from itertools import groupby
def added(lib):
    tables=list(load(lib,'sign_comp_matrix'))
    order=sorted((k[2:]for k in tables[0]if k.startswith('v_')),key=natural)
    valid={(r['api'],s,r['signature'])for r in tables for s in order if r['v_'+s] is True}
    specs=defaultdict(set)
    for row in load(lib,'benchmark_t3'):
        k,v,s=row['api'],row['version'],row['gt_signature']
        p=parse(k,s)
        # A single authoritative row for both the matrix and the benchmark.
        if (k,v,s)not in valid or not p or not re.fullmatch(r'[a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)+',k):continue
        names=tuple(x[0]for x in p)
        if not 1<=len(names)<=14 or len(set(names))!=len(names):continue
        if not all(re.fullmatch('[A-Za-z_][A-Za-z_0-9]{0,28}',x)for x in names):continue
        specs[k,v].add(names)
    out=[]
    for k in sorted(set(x[0]for x in specs)):
        for a,b in zip(order,order[1:]):
            if len(specs[k,a])!=1 or len(specs[k,b])!=1:continue
            x,=specs[k,a];y,=specs[k,b]
            if len(y)!=len(x)+1 or len(set(y)-set(x))!=1:continue
            new,=set(y)-set(x);at=y.index(new)
            if x!=y[:at]+y[at+1:]:continue
            out.append(dict(api=k,lib=lib,old=a,new=b,before=list(x),after=list(y),name=new,index=at))
    return out
def unique(z):
    # Select one deterministic representative per API basename and ordered signature pair.
    seen=set();kept=[]
    for row in sorted(z,key=lambda r:fp(['libevo-1',r])):
        ids={('api',row['api'].split('.')[-1].casefold()),('signature',tuple(row['before']),tuple(row['after']))}
        if ids&seen:continue
        kept.append(row);seen.update(ids)
    return kept
def main():
    z=[]
    for lib in LIBS:
        a=added(lib)
        print(lib,len(a),len(set(r['api']for r in a)),len(set(r['name']for r in a)))
        z.extend(a)
    kept=unique(z)
    print('kept',len(kept),Counter(row['lib']for row in kept))
    print('position',Counter(row['index']==len(row['before'])for row in kept))
    print('changes',Counter(row['name']for row in kept).most_common(14))
    print('versions',Counter((r['lib'],r['old'],r['new'])for r in kept))
    print('counts',len(set(tuple(x['before'])for x in kept)),len(set(tuple(x['after'])for x in kept)))
    if kept:
        n=ROOT/'external/cl-data/libevo_deltas.json'
        d=dict(commit=cfg['rev'],file=fp(cfg['files']),rows=kept)
        if n.exists():assert json.loads(n.read_text())==d
        else:n.write_text(json.dumps(d,indent=2)+'\n')
        print('derived',sha(n))
if __name__=='__main__':main()
