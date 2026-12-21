"""Two matched jobs in parallel per training seed."""
from replicate_routes import submit
import sys

if __name__=='__main__':
    model=sys.argv[1]
    seeds=list(map(int,sys.argv[2].split(',')))
    parents=sys.argv[3:]
    assert len(parents)<=2
    jobs=[]
    for seed in seeds:
        for mode in ('one','all'):
            large=model=='olmo7'
            jobs.append(('h200' if large else 'h100',f'ed-rub-{model}-{seed}-{mode}',
                   '00:55:00' if large else '00:35:00',
                  ['src/rubric_train.py',model,str(seed),mode,'--tokens','4096' if large else '6144']))
    submit('rubric_'+model+'_'+str(seeds[0]),jobs,parents+[None]*(2-len(parents)))
