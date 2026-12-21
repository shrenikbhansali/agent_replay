"""Replay initial CLINC predictions and measure a zero-update reader on the very same scoring format."""
import argparse
import json
import numpy as np
from pathlib import Path
import torch
from lmcore import Reader,now,ROOT,make_run,meta,sha
import routes as r
import route_train as tr
import reload


def main():
    p=argparse.ArgumentParser()
    p.add_argument('format',choices=['direct','intent'])
    p.add_argument('--model',default='olmo1')
    opt=p.parse_args()
    tic=now()
    out=make_run(f'replay_{opt.model}_{opt.format}',opt,[__file__,r.__file__,tr.__file__,reload.__file__])
    arm='partial' if opt.format=='intent' else 'observed'
    meta_rows={}
    for name in ('clinc','bank'):
        dest=out/name
        dest.mkdir()
        src,log=r.read_file(name,'test',0)
        dim=r.COLS[name] if opt.format=='intent' else r.Q
        reader=Reader(opt.model,11,dest,labels=[' '+c for c in r.LETTERS[:dim]])
        reader.reset()
        prob,z=tr.infer(reader,arm,log)
        arr={'normal':prob}
        if z is not None:arr['normal_z']=z
        np.savez_compressed(dest/'untrained.npz',**arr)
        if name=='clinc':
            count=0
            for d in sorted((ROOT/'runs').glob(f'route_clinc_{opt.model}_11_*')):
                if not (d/'recovered.json').exists():continue
                a=json.loads((d/'args.json').read_text())
                if (a['arm'] in r.STRUCTURED)!=(opt.format=='intent'):continue
                assert json.loads((d/'recovered.json').read_text())['pred_digest']==sha(d/'pred.npz')
                reload.restore(reader,d)
                reference=np.load(d/'pred.npz')
                errors={}
                for k in reference.files:
                    if k.endswith('_z'):continue
                    b,z=tr.infer(reader,a['arm'],log,k)
                    errors[k]=float(np.max(np.abs(reference[k]-b)))
                    if z is not None:errors[k+'_z']=float(np.max(np.abs(reference[k+'_z']-z)))
                print(a['arm'],errors)
                meta_rows[d.name]=errors
                meta(dest/(a['arm']+'.json'),errors)
                assert max(errors.values())<1e-5
                count+=1
            assert count==(2 if opt.format=='intent' else 5)
        meta(dest/'counts.json',reader.counts)
        del reader
    meta(out/'complete.json',dict(elapsed=now()-tic,recovered=meta_rows))


if __name__=='__main__':main()
