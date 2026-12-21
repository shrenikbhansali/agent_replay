"""Derive sidecar metadata for a reporting exception after all arrays saved, never modify predictions."""
from stats_io import *
import ast
import routes as r

def recover():
    for d in RUNS.glob('route_clinc_olmo1_11_*'):
        if (d/'complete.json').exists() or (d/'recovered.json').exists() or not (d/'pred.npz').exists():continue
        jid=int(d.name.split('_')[-1])
        if jid not in (7758298,7758300,7758301,7758302,7758303,7758304,7758314):continue
        log=next((ROOT/'logs').glob('*-'+str(jid)+'.log')).read_text()
        if "TypeError: dict() got multiple values for keyword argument 'eval'" not in log:continue
        assert digest(d/'code/route_train.py')==digest(ROOT/'src/prior/route_train_01.py')
        arm=load(d/'args.json')['arm']
        timing={line.split()[1]:ast.literal_eval(line.split(' ',2)[2]) for line in log.splitlines() if line.startswith('eval ')}
        keys={'normal','reverse'}
        if arm in ('static','observed'):keys.add('resolved')
        assert set(timing)==keys
        data=load(d/'trained.json')
        assert (d/'adapter/adapter_model.safetensors').is_file()
        assert data['counts']['steps']==935
        assert len((d/'learning.csv').read_text().splitlines())==936
        with np.load(d/'pred.npz') as z:
            for k in keys:
                assert z[k].shape==(4461,2,3) and np.isfinite(z[k]).all()
            if arm in r.STRUCTURED:
                assert all(z[k+'_z'].shape==(4461,15) for k in keys)
        meta=dict(arm=arm,elapsed_s=None,train_s=data['train_s'],metrics_time=timing,peak=None,
                  recovered=True,status='failed metadata write, outputs saved',pred_digest=digest(d/'pred.npz'),
                  train=data['counts']['train'],train_padded=data['counts']['train_padded'])
        (d/'recovered.json').write_text(json.dumps(meta,indent=2)+'\n')
        print(d.name,'metadata recovered')
if __name__=='__main__':recover()
