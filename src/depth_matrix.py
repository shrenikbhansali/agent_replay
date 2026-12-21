"""Use optional.model unmodified across independent calls with a single Python interpreter."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
AUTO=ROOT.parent/'autoresearch'
sys.path.insert(0,str(AUTO))
from optional import model


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('seed',type=int)
    parser.add_argument('--target',choices=('qk','vo','all'),default='qk')
    opt=parser.parse_args()
    os.chdir(AUTO)
    import torch
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    start=time.monotonic()
    out=ROOT/'runs'/f"depth_{opt.name}_{opt.seed}_{opt.target}_{os.environ['SLURM_JOB_ID']}"
    out.mkdir(parents=True,exist_ok=False)
    cells=[('natural','repeat'),('natural','variable'),('mixed','repeat'),('paired','repeat')]
    hashes=set()
    for mode,condition in cells:
        dest=out/f'{mode}-{condition}'
        sys.argv=['optional.model','--model',str(ROOT/'models'/opt.name),'--out',str(dest),
                  '--seed',str(opt.seed),'--workflows','64','--pairs','8','--warm','64',
                  '--depths','0','16','64','128','--mode',mode,'--condition',condition,
                  '--eval-condition','repeat','--target',opt.target,'--eval-batch','32','--seconds','600']
        print('###',' '.join(sys.argv))
        before=time.monotonic()
        model.main()
        digest=hashlib.sha256((dest/'inputs.json').read_bytes()).hexdigest()
        hashes.add(digest)
        with (out/'cells.jsonl').open('a') as f:
            f.write(json.dumps(dict(cell=dest.name,argv=sys.argv,seconds=time.monotonic()-before,
                                     input_digest=digest,elapsed=time.monotonic()-start))+'\n')
        gc.collect()
        torch.cuda.empty_cache()
    assert len(hashes)==1
    (out/'complete.txt').write_text(f'{time.monotonic()-start:.4f} seconds\n')


if __name__=='__main__':main()
