"""Command-line interface for the independent replay and scoring functions, with explicit seeds."""
import sys
from api_replay import tag, replay, proof
SEEDS={268:'a0',1681:'b1',7611:'b2',4709:'b3'}
METHODS=['visible','mix','pair','blind','target']
def identify(label):
    size,method,s=label.split('-')
    seed=int(s)
    assert method in METHODS and size in ('1','7')
    return tag('olmo'+size,method,seed,SEEDS[seed])
if __name__=='__main__':
    action=sys.argv[1]
    for label in sys.argv[2:]:
        code=identify(label)
        if action=='replay':replay(code)
        else:
            assert action in ('dev','confirm')
            from api_held import grade
            grade(code,3,action)
