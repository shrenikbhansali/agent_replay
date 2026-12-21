"""Two or more independent lanes per predeclared supervised comparison."""
from replicate_routes import submit
import sys

if __name__=='__main__':
    model=sys.argv[1]
    seeds=list(map(int,sys.argv[2].split(',')))
    lanes=int(sys.argv[3])
    parents=sys.argv[4:]
    assert 1<=lanes<=8 and len(parents)<=lanes
    jobs=[]
    for seed in seeds:
        for mode in ('one','paired','ipw','mixed'):
            large=model=='olmo7'
            jobs.append(('h200' if large else 'h100',f'ed-judge-{model}-{seed}-{mode}',
                   '00:50:00' if large else '00:25:00',
                  ['src/judgment_train.py',model,str(seed),mode,'--tokens','4096' if large else '6144']))
    submit('judge_'+model+'_'+str(seeds[0]),jobs,parents+[None]*(lanes-len(parents)))
