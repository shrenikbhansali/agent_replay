"""Evaluate deterministic correct, foiled and invalid test doubles before any real grades."""
from grade466 import *
from seal466 import first
def test():
    ref=read(REF)['answers'];doc=load();ids=doc['ids']
    rng=np.random.default_rng(466)
    gen={};truth={};rev={}
    for v,k,c in itertools.product('DM',SEEDS,['OB00']+[f'ON{i}{j}'for i in range(3)for j in range(3)]):
        key=enumerated(v,k,c);good=rng.integers(0,3,len(ids))
        truth[key]=good==0;rev[key]=good==1
        gen[key]={u:dict(sql=[ref[u]['sql'],ref[u]['alternative'],None][z],top_masked=0,eos=True,inp=4,out=3)for u,z in zip(ids,good)}
    exe,n=first(doc,gen)
    keys=sorted(gen)
    idx={k:i for i,k in enumerate(keys)}
    X=unpack(ids,keys,exe,gen)
    ext,s=assess(doc,gen,exe,keys,ref)
    assert np.array_equal(ext['pass_count']==32,[truth[k]for k in keys])
    assert np.array_equal(ext['foil'],[rev[k]for k in keys])
    dest=OUT/('fixtures_'+os.environ['SLURM_JOB_ID'])
    dest.mkdir()
    compare(dest,doc,idx,X,ext,ref)
    print('checks passed')
if __name__=='__main__':test()
