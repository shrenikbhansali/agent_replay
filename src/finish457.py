"""Run the original second-stage evaluator and ranking in separate processes after replay."""
from pack448 import run
import sys
from board448 import OUT,read,sha,ROOT,ARMS
k=sys.argv[1]
r=read(OUT/f'replay_ties_7_{k}.json')
assert r['script']==sha(ROOT/'src'/'ties457.py') and set(r['banks'])==set(ARMS)
run('trial448.py','7',k)
run('rank448.py','7',k)
