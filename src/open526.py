"""Free text commands without access to admissible actions. Training games only."""
from generate526 import *
from procedure519 import collect,materials,panels
import re
OUT=ROOT/'results/program/526'
PLAN=ROOT/'notes/526_pre.md'
def files():return [Path(__file__),ROOT/'src/procedure519.py',PLAN,*basefiles(),*materials()]
def pins526():return {str(k.relative_to(ROOT)):sha(k)for k in files()}
def name(m):return 'open526_'+m
def msg(g):
    intro=g.initial[0].split('Your task is to: ')[0].strip()[-1800:]
    q=('You operate a robot in a text game. Finish the task using as few actions as possible. '
    'Use only object and location names with their numbers. Go to likely places, open closed containers, '
    'locate the desired item and take it before using, treating or delivering it. '
    'Go to the relevant place before an action there. Do not repeat ineffective actions. '
    'Use the command forms below with the correct names and numbers from your observations. '
    'Examples of separate commands:\ngo to countertop 1\nopen cabinet 2\ntake apple 1 from countertop 1\n'
    'clean mug 1 with sinkbasin 1\nheat egg 1 with microwave 1\ncool lettuce 1 with fridge 1\n'
    'move pen 2 to desk 1\nuse desklamp 1\nexamine drawer 1\ninventory\nlook\n\n'
    'Starting observation:\n'+intro+'\nGoal: '+g.goal)
    past=g.moves
    if len(past)>7:q+='\nPrevious commands: '+' | '.join(m[0]for m in past[:-7])[-900:]
    if past:q+='\nRecent interaction:\n'+'\n'.join('> '+m[0]+'\n'+m[3].strip()[-420:]for m in past[-7:])[-2360:]
    q+='\nGoal: '+g.goal+'\nGive only the single next game command on one line, without explanation.'
    return q
def command(text):
    first=(text.strip().splitlines()or [''])[0].lower()
    clean=re.sub(r'^(?:next )?(?:action|command)\s*:\s*','',first.strip(' >\t\x60*'))
    clean=' '.join(clean.strip(' \t>\'"\x60*.:').split())
    if not clean or any(ord(x)<32 for x in clean):return 'invalid 526'
    return clean
def dec(s,r):return dict(action=command(s),rec=r)
def read(r):
    def select(need):
        texts={i:msg(g)for i,g in need.items()}
        batch=greedy(r,texts)
        return {i:dec(decoded(r.tok,v),v)for i,v in batch.items()}
    return select
def main(m):
    import torch
    from lmcore import make_run
    assert m in ('olmo7','zd','olmo1','olmo13')
    torch.set_num_threads(1);torch.backends.cuda.enable_cudnn_sdp(False)
    t=time.monotonic();keys=panels()['bank'];assert len(keys)==120
    a=NS(m=m,seed=10526,tag='bank',limit=24)
    d=make_run(name(m),a,files());r=actor(m,d,a.seed)
    rep=collect(keys,d,['direct'],read(r))
    print('done',put(d/'complete.json',dict(**rep,model=m,pins=pins526(),seconds=time.monotonic()-t,
             peak=torch.cuda.max_memory_allocated()/2**20)))
if __name__=='__main__':
    os.umask(0o077);main(*sys.argv[1:])

