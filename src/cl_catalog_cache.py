"""Read the signed teacher artifacts without any intent or oracle label."""
from cl_catalog import *
from cl_address import load

def archive(ds,model,seed):
    p,=ROOT.glob(f'runs/catteacher_{ds}_{model}_{seed}_*/complete.json')
    d=load(p)
    q=p.parent
    for k,h in d['hashes'].items():assert sha(q/(k+'.npz'))==h
    assert (d['ds'],d['model'],d['seed'])==(ds,model,seed)
    for n in ['cl_catalog.py','cl_transport.py','cl_delta.py','cl_address.py']:
        assert sha(q/'code'/n)==sha(ROOT/'src'/n)
    return q,d

def get_rows(ds,model,seed,arm):
    prev,d=archive(ds,model,seed)
    h=history(ds,seed);data=prepare(h)
    assert (fp(h),fp(data))==(d['log'],d['catalog'])
    with np.load(prev/'decisions.npz')as reader:
        rows=build(data,h,dict(reader),ds,seed,arm)
    if arm=='consistent'or arm in ('usual','soft','anchor','oracle'):assert fp(rows)==d['rows']
    if arm=='oracle':
        dest=ROOT/'results'/'cl'/('catalog_'+model)/f'oracle_{ds}_{seed}.npz'
        with np.load(dest)as f:
            assert str(f['hash'])==sha(prev/'complete.json')
            assert str(f['input_fp'])==d['rows']
            labels=np.eye(3)[f['y']]
    else:
        with np.load(prev/'targets.npz')as f:labels=f[arm]
        if arm in (*BASE,'literal'):assert np.array_equal(labels,simple(rows))
    assert labels.shape==(N*AUG,3)and labels.min()>=-1e-10 and abs(labels.sum(1)-1).max()<1e-9
    return prev,d,h,rows,labels
