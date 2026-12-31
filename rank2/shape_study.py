"""Census of finite report ambiguity, infeasible shape assumptions, and sampling error."""
from pathlib import Path
from math import comb
import gzip,json,sys,os
from fractions import Fraction as Q
from rank2.source_transfer import ROOT,sha
from rank2.shape import variation,intervals,verify,diagnose,verify_diagnosis

BINS=Q(1,20_000)
CAPS={'box':None,'monotone':Q(0),'rise10':Q(1,10)}
CASES=('pair','powers','exchange','short','powers_noisy','short_noisy')
GROUPS=dict(ppe_a=['ppe_math','ppe_ifeval','ppe_gpqa'],ppe_b=['ppe_mbpp_plus','ppe_mmlu_pro','rb'],
         ace=['college_math','minerva_math','gaokao2023en','olympiadbench'],
         quant=['gsm','math_extra','h7','h6','llama_gsm','llama_math'])

def targets(t,kind):
    if kind=='pair':return [2]
    if 'powers' in kind:return [2**i for i in range(1,t.bit_length())]
    if kind=='exchange':
        return {4:[2,4],32:[2,5,10,20,30],64:[2,5,10,21,41,61]}[t]
    if 'short' in kind:
        return {4:[2,3,4],32:[2,3,4,6,9,13,18,24,29,32],
                64:[2,3,4,6,10,14,22,32,44,56,63]}[t]
    raise ValueError(kind)

def releases(t,curve,kind,radius):
    extra=radius if kind.endswith('_noisy') else Q(0)
    span={1:(curve[0]-extra,curve[0]+extra)}
    for k in targets(t,kind):
        v=curve[k-1]
        if kind=='pair':span[k]=(v,v)
        else:
            q=Q(round(10000*v),10000)
            span[k]=(q-BINS-extra,q+BINS+extra)
    return span

def process(data,a,kind):
    t=data['t'];n=data['n']
    den=int(data['exact_den']);row=[int(i) for i in data['exact_num'][a]]
    v=variation([Q(x,den) for x in row])
    curve=[Q(sum(y*comb(t-i-1,k-1) for i,y in enumerate(row)),den*comb(t,k)) for k in range(1,t+1)]
    assert list(map(float,curve))==data['utility'][a]
    # Fixed archived means. Noisy variant instead enlarges all constraints
    # by one bootstrap half-width for all models and k in the field.
    r=Q(str(data['bands']['global_max'][0]))
    span=releases(t,curve,kind,r)
    all_caps=dict(CAPS)
    if kind in ['pair','powers']:all_caps.update(actual=v)
    if kind.endswith('noisy'):all_caps.pop('rise10')
    proof=dict(minimum=diagnose(t,span),shapes={})
    m=verify_diagnosis(t,span,proof['minimum'])
    assert m is not None and m<=v
    result=dict(model=data['models'][a],t=t,n=n,kind=kind,a=a,variation=str(v),minimum=str(m),shapes={})
    for code,cap in all_caps.items():
        z=intervals(t,span,cap)
        cert=verify(t,span,cap,z)
        proof['shapes'][code]=z
        assert bool(cert)==(cap is None or cap>=m)
        r0=dict(compatible=bool(cert),contains_profile=bool(cap is None or cap>=v))
        if cert:
            low=[c[0] for c in cert.values()];high=[c[1] for c in cert.values()]
            radius=[float((b-a)/2) for a,b in zip(low,high)]
            miss=max([Q(0)]+[max(a-v,v-b) for a,b,v in zip(low,high,curve[1:],strict=True)])
            if r0['contains_profile']:assert not miss
            r0.update(lo=list(map(float,low)),hi=list(map(float,high)),worst=max(radius),end=radius[-1],
                worst_k=radius.index(max(radius))+2,max_miss=float(miss),covers=not bool(miss))
        result['shapes'][code]=r0
    return result,proof

def run(name,out):
    p=ROOT/f'rank2/evidence/census/{name}_census.json'
    x=json.loads(p.read_text())
    result=dict(job=os.environ['SLURM_JOB_ID'],name=name,source=sha(p),code=sha(Path(__file__)),
       shape=sha(ROOT/'rank2/shape.py'),records={})
    for kind in CASES:
        blocks=[];proofs=[]
        for a in range(x['j']):
            r,h=process(x,a,kind)
            blocks.append(r);proofs.append(h)
        filename=out/f'{name}_{kind}.json.gz'
        filename.write_bytes(gzip.compress(json.dumps(proofs,separators=(',',':')).encode(),mtime=0))
        result['records'][kind]=dict(rows=blocks,sha=sha(filename))
        print(name,kind,'models',len(blocks),'monotone feasible',sum(r['shapes']['monotone']['compatible'] for r in blocks),flush=True)
    (out/f'{name}_shape.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    for selected in sys.argv[1:]:
        for name in GROUPS.get(selected,[selected]):
            run(name,Path(os.environ['RANK_PRIVATE']))
