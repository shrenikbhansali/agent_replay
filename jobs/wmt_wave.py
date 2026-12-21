from replicate_routes import submit
import sys
if __name__=='__main__':
    tasks=[]
    for model,seed in [('olmo1',11),('olmo7',11),('olmo1',23),('olmo1',47)]:
        heavy=model=='olmo7'
        tasks.append(('h200' if heavy else 'h100',f'ed-wmt-{model}-{seed}',
           '01:05:00' if heavy else '00:40:00',['src/wmt_train.py',model,str(seed),'--tokens','6144' if heavy else '8192']))
    submit('wmt',tasks,sys.argv[1:])
