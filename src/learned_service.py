"""Transport, snapshot and file checks for study 121."""
import numpy as np
from learned import *

FILES=('learned.py','news_source.py','learned_worker.py','learned_plan.py','learned_service.py','learned_reader.py','learned_stage.py',
       'euro.py','euro_source.py','assisted_audit.py','assist_features.py','learned_features.py','news.py','lmcore.py','reload.py','sent.py')

def check_launch(stage,signature):
    design()
    assert stage in ['paid','validation']
    src=LAUNCH if stage=='paid' else COMMIT
    assert digest(src)==signature
    setup=load(LAUNCH)
    assert setup['code']==codes(FILES) and setup['prep']==digest(PREP) and setup['plan']==digest(PLAN)
    assert setup['features']==digest(FEATURES)
    if stage=='validation':
        assert load(COMMIT)['launch']==digest(LAUNCH)
    assert setup['parent']==digest(euro.LAUNCH) and setup['trained']==load(euro.LAUNCH)['trained']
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

