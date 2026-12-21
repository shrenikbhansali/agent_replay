from learned import *
from learned_plan import run
from learned_reader import validate_estimate
for b in (0,1):
    X=Fmat(b)
    for s in range(6):
        for arm in range(2):
            log=[]
            def fake(phase,a,prev):
                x=np.zeros((2,len(prev)),bool)
                y=np.ones(len(a),bool)
                log.append(dict(phase=phase,arm=arm,signals={i:(ix,v)for i,(ix,v) in enumerate([(a,y),(prev,x[0]),(prev,x[1])])if len(ix)}))
                return y,x
            z=run(s,b,arm,fake,X)
            print(b,s,arm,z['rank'],z['low'],z['balance'],z['estimate'][0]-N,flush=True)
            print('check',validate_estimate(s,b,arm,log,z,X),flush=True)
