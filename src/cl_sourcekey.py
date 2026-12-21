"""Two equally predictive keys. Read the selected training stream independently of evaluation."""
from cl_calls import *
from cl_delta import roll
SOURCE=ROOT/'results/cl/key_feed'
STAMP=SOURCE/'proof.json'
KEYS=('customer','account')
BEFORE={'retain':'initial','recover':'shuffle'}
PERIOD={'retain':'current','recover':'practice'}
SAMPLE={'retain':'current','recover':'familiar'}
SCHEDULE={'retain':'steady','recover':'familiar'}
def head(first,user,acct):
    f='Customer: '+user;g='Account: '+acct
    assert first in KEYS
    return ('Draft one tool call as JSON with name and arguments. Use the service’s usual settings plus any overrides.\n'
           +'\n'.join([f,g]if first=='customer'else[g,f]))
def pair(first,u,v,text):
    return head(first,u,v)+'\nRequest: '+text.split('\nRequest: ',1)[1]
def sample(branch,first,key):
    assert branch in BEFORE and first in KEYS and key in KEYS
    return '_'.join([branch,first,key])
def testfile(branch,first):return 'probe_'+branch+'_'+first
def inputfile(s,k):return SOURCE/str(s)/(k+'.json')
def records(s,k):
    p=inputfile(s,k)
    assert sha(p)==loads(STAMP)[str(s)]['files'][k]
    return loads(p)
def tag(m,s,h,branch,first,key):return f'cue_{m}_{s}_{h}_{sample(branch,first,key)}'
def target(m,s,h,branch,first,key):
    f,=ROOT.glob(f'runs/{tag(m,s,h,branch,first,key)}_*/complete.json')
    return f.parent

