from replicate_routes import submit
import sys
if __name__=='__main__':
    model=sys.argv[1]
    seeds=list(map(int,sys.argv[2].split(',')))
    tasks=[]
    heavy=model=='olmo7'
    for seed in seeds:
        for mode in ('one','paired','mixed','ipw'):
            tasks.append(('h200' if heavy else 'h100',f'ed-ut-{model}-{seed}-{mode}',
                  '01:00:00' if heavy else '00:35:00',['src/utility_train.py',model,str(seed),mode,'--tokens','6144' if heavy else '8192']))
    submit('utility_'+model,tasks,sys.argv[3:])
