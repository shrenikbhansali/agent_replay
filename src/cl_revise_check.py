"""Validate full JSON trajectories, accounting, hidden-list invariance and the static limit."""
from cl_revise_engine import *
def tests():
    s=101
    pub=public(s);start=time.monotonic()
    with compile_solver()as api:
        n=0
        for h in (0,1):
            env=base(s,h,pub)
            z,obs=model('olmo7',s,h,pub)
            # Reproduce old, static experiments in the hard support limit.
            r,q,_,_=simulate(api,env,z,sample(s,pub,env,0),B,1e5)
            known,=[v for v in csv.DictReader((PANEL/'olmo7/agents.csv').open())if
                    v['stage']=='shuffle'and v['method']=='matching'and int(v['h'])==h and int(v['seed'])==s]
            for id,k in [(0,'mistakes'),(1,'first'),(2,'flawless'),(3,'exact')]:
                assert abs(r[:,:,0,id].mean()-float(known[k]))<.0001,(id,h,r[:,:,0,id].mean(),known[k])
            print('checked static',h,r[:,:,0,0].mean(),flush=True)
            for unit,held in [(1,15),(0,15),(1,20),(4,10),(10,0),(10,20),(0,20)]:
                envcut=base(s,h,pub,5)
                y=sample(s,pub,envcut,unit)
                assert np.array_equal(y,sample(s,pub,env,unit)[:5])
                res,ld,gap,d=simulate(api,envcut,z,y,held)
                for mode in ('joint','local'):
                    replay(envcut,pub,obs,y,held,2.,res,r=1,strategy=mode)
                    n+=64*B
                # Changing the omitted template values in a second run cannot affect the first.
                aux={k:a.copy()for k,a in envcut.items()}
                aux['records'][:,held:]=0
                r2,ld2,*_=simulate(api,aux,z,y,held)
                assert np.array_equal(res,r2)and np.array_equal(ld,ld2)
                print('checked trajectories',h,unit,held,n,round(time.monotonic()-start,2),flush=True)
    print('verified',n,'proposals against independent policy')
if __name__=='__main__':tests()
