from replicate_routes import submit
import sys
if __name__=='__main__':
    model=sys.argv[1]
    seeds=list(map(int,sys.argv[2].split(',')))
    nlanes=int(sys.argv[3]);parents=sys.argv[4:]
    assert 1<=nlanes<=8 and len(parents)<=nlanes
    tasks=[]
    heavy=model=='olmo7'
    for seed in seeds:
        for arm in ('same','decoy','rename','replay','fresh','separate'):
            for data in ('bank','clinc'):
                h200=heavy or (arm in ('decoy','replay','separate') and model=='olmo1')
                tasks.append(('h200' if h200 else 'h100',f'ed-pr-{model}-{data}-{arm}-{seed}',
                           '01:00:00' if heavy else '00:25:00',['src/repeated_train.py',model,data,str(seed),arm]))
    submit('repeated_'+model+'_'+str(seeds[0]),tasks,parents+[None]*(nlanes-len(parents)))
