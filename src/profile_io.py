"""Read or validate the exact data for study 283. Never load verifier files here."""
from graph_tasks import ROOT,OUT,sha,read
from graph_public import AREACODES,load,paths
from api_bank import completed,verify
import numpy as np
SAVE=('profile_io','profile_run','profile_schedule','graph_tasks','graph_split','graph_public','graph_train',
      'archive_fit','graph_store','agent_signals','skill_pressure','skill_prior','solver_data','api_bank')
NOTE=ROOT/'notes/283_profile_pre.md'
def stem(a):return f'{a.model}_{a.area}_{a.config}_{a.seed}_{a.loss}_{a.tag}'
def profile(a):return OUT/f'profile283_{a.model}_{a.area}_{a.config}_{a.seed}.json'
def input_paths(a):return [*paths(AREACODES[a.area]),profile(a),OUT/f'approvals278_{a.model}_{a.area}_both.json']
def ingredients(a):
    schedule,record=input_paths(a)[-2:]
    z=read(schedule)
    assert z['log']==sha(record)and z['model']==a.model and z['area']==a.area and z['seed']==a.seed and z['config']==a.config
    assert z['batch']==16 and z['steps']==len(z['batches'])==96
    for batch in z['batches']:
        assert len(batch['params'])==len(batch['pairs'])==16 and batch['tau']>0
        assert np.isfinite(np.array(batch['params'])).all()
    return z,read(record)['plans']
def verify_run(a):
    label=stem(a)
    d=completed('g283_'+label)
    h=verify(d,[f'{k}.py'for k in ('lmcore',*SAVE)])
    assert h[NOTE.name]==sha(NOTE)==sha(d/'code'/NOTE.name)
    info=read(d/'done.json')
    args=read(d/'args.json')
    for k in ('model','area','config','seed','loss','tag'):
        assert args[k]==getattr(a,k)
    assert info['label']==label and args['lr']==3e-5 and info['files']=={p.name:sha(p)for p in input_paths(a)}
    assert info['scores']==sha(d/'scores.npy')and info['adapter']==sha(d/'adapter'/'adapter_model.safetensors')
    assert info['trace']==sha(d/'loss.npy')and info['l2']>0
    trace=np.load(d/'loss.npy')
    z,plans=ingredients(a)
    assert len(trace)==info['counts']['steps']==z['steps']and np.isfinite(trace).all()
    data=load(AREACODES[a.area])
    keys=[k for k in data if k[0]=='dev'or k[1]in plans]
    assert info['keys']==[list(k)for k in keys]and len(keys)==len(info['shapes'])
    scores=np.load(d/'scores.npy')
    assert scores.ndim==1 and np.isfinite(scores).all()
    out={};ptr=0
    for k,n in zip(keys,info['shapes']):
        assert n==len(data[k]['menu'])
        out[k[1]]=scores[ptr:ptr+n*n].reshape(n,n).astype(float);ptr+=n*n
    assert len(out)==len(keys)and ptr==len(scores)
    stats=dict(job=d.name.split('_')[-1],l2=info['l2'],time=info['wall'],peak=info['peak'],
             mae=info['initial_mae'],initial=trace[:16,0].mean(),final=trace[-16:,0].mean(),**info['counts'])
    return out,stats

