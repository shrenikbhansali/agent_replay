"""Transport, snapshot and file checks for study 115."""
import numpy as np
from euro import *

FILES=('euro.py','euro_source.py','euro_worker.py','euro_plan.py','euro_service.py','euro_reader.py','euro_stage.py',
       'stopped_audit.py','balanced_three.py','stop_ci.py','stopped_ci.py','stop_cdf.cpp','lmcore.py','reload.py','sent.py')

def check_launch(stage,signature):
    design()
    assert stage in ['paid','validation']
    src=LAUNCH if stage=='paid' else COMMIT
    assert digest(src)==signature
    setup=load(LAUNCH)
    assert setup['code']==codes(FILES) and setup['prep']==digest(PREP) and setup['plan']==digest(PLAN)
    if stage=='validation':
        assert load(COMMIT)['launch']==digest(LAUNCH)
    return setup

def result_file(stage,sid,band):
    p,=[z.parent for z in (ROOT/'runs').glob(name(stage,sid,band)+'_*/done.json')]
    return p

def confirm(sid,cfg):
    root=trained(sid)
    info=cfg['trained'][str(sid)]
    assert root.name==info['folder'] and digest(root/'complete.json')==info['receipt']
    return root

def validation_request(sid,band):
    known=load(COMMIT)['masks'][str(sid)+'_'+str(band)]
    return restore(mask(sid,band),known)

def info_line(path,obj):
    import json
    with path.open('x')as f:
        json.dump(obj,f,sort_keys=True,allow_nan=False)
        f.write('\n')
    return digest(path)

