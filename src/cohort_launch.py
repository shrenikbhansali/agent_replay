"""Create a fixed manifest before any predictions at this size."""
from cohort import *


def main(size):
    folder=path(size);folder.mkdir(exist_ok=True)
    protocol()
    t,info=get_tokens(size)
    with np.load(DEST/'keys.npz') as z:assert np.array_equal(z['positions'],t['uid'])
    for k in names(size):
        m=load(ROOT/'env'/(k+'.json'))
        assert m['model_type']=='olmo2'
        for file,h in info['files'].items():assert m['files'][file]['sha256']==h
    decision=dict(size=size,panels=PANELS,n=N,plan=digest(PLAN),tokens=digest(metadata(size)),
                  orders=[vecsha(permutation(size,i)) for i in range(PANELS)],
                  models={k:digest(ROOT/'env'/(k+'.json')) for k in names(size)},
                  code={f:digest(ROOT/'src'/f) for f in ['cohort.py','cohort_schedule.py','cohort_worker.py','lmcore.py','sent.py']})
    print(stamp(folder/'launch.json',decision))


if __name__=='__main__':main(int(sys.argv[1]))
