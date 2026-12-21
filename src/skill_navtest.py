"""Probe using only legal public text, no privileged information."""
from skill_rooms import *
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
def run(pair):
    i,d=pair
    observations=[]
    random.seed(229)
    s=Play()
    for trial in range(2):
        pp=list_places(s.load(d))
        if trial:random.shuffle(pp)
        obs={}
        for k in pp:
            go=s.step('go to '+k)
            ans=go
            if 'nothing happens' in go.lower():ans=s.step('examine '+k)
            prev=ans
            if 'closed' in ans.lower():ans=s.step('open '+k)
            if 'you see' not in ans.lower() or k not in ans.lower() or go=='Nothing happens.':
                print('nav',i,trial,k,go[:80],prev[:100],ans[:85],flush=True)
            obs[k]=ans
        observations.append(obs)
    print('DIFF',i,[k for k in pp if observations[0][k]!=observations[1][k]],flush=True)
if __name__=='__main__':
    cases=[(i,d)for i,(p,d)in enumerate(islice(games(),39)) if i in [2,6,7,11,16,24,28,31,33,35,36,37]]
    with ProcessPoolExecutor(4)as w:list(w.map(run,cases))
