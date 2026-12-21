"""312. Same measurement for the 307 training replications."""
from teach_numpy import select
if __name__=='__main__':select()
import sys
import response_history as trial
def index(m,a,p):
    assert p[0]in 'PULV'and p[1:]in ('307','317','327')
    rule='portable'if p[0]in 'PV'else'uniform'
    deploy='portable'if p[0]in 'PU'else'live'
    seed=p[1:]
    return f'live305_{m}_{a}_{rule}_{deploy}_normal_full_{seed}_{deploy[0]}{seed}'
if __name__=='__main__':
    m,a=sys.argv[1:3]
    trial.get_name=index
    for seed in sys.argv[3:]:
        for arm in 'PULV':trial.run(m,a,arm+seed)
