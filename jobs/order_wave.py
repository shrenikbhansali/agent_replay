"""Submit 17 arms in six independent Slurm dependency chains."""
import sys
from replicate_routes import submit

if __name__=='__main__':
    jobs=[]
    for seed in (11,23,47):
        for name in ('clinc','bank'):
            for mode in ('confounded','crossed','paired'):
                jobs.append(('h200' if mode=='paired' else 'h100',f'ed-order-{name}-{mode}-{seed}',
                    '00:20:00',['src/order_train.py','olmo1',name,str(seed),mode]))
    submit('order',jobs,list(sys.argv[1:])+[None]*(6-len(sys.argv[1:])))
