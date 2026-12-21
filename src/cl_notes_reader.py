"""Isolate one unchanged reader from the continual model and the answer key."""
from cl_notes import *
from cl_delta import roll
import re
QDIR=OUT/'notes_questions'
LABELS=tuple(' '+x for x in 'ABCD')
OPT=('free0','free1','free2','free3','seen','32_raw_4','32_center_4','32_match_4',
     '64_raw_4','64_center_4','64_match_4','64_c_match_4')
def rname(m,s):return 'notesreader_'+m+'_'+str(s)
def rfolder(m,s):
    f,=ROOT.glob('runs/'+rname(m,s)+'_*/complete.json')
    return f.parent
def qpath(m,s,key):return QDIR/rname(m,s)/(key+'.json')
def sort_options(s,j):
    base=roll('215 positions',s,j).sample(range(4),4)
    return [base[i:]+base[:i]for i in range(4)]
def prompts(q,note,order):
    text=note.strip()
    # Use ordinary display text for every note. Escape control delimiters if a failed generation emits one.
    note=' '.join(text.replace('<|','< |').replace('|>','| >').split())
    opts=q['options']
    for perm in order:
        yield ('Choose the reply that best answers the user and follows their saved preference if it is relevant. '
              'Respond with only the letter A, B, C, or D.'
              +'\nSaved preference: '+(note or '(none)')
              +'\nUser request: '+q['question']
              +'\nPossible replies:\n'+'\n'.join(c+'. '+opts[v]for c,v in zip('ABCD',perm)))
def formatted(tok,text):
    return tok.apply_chat_template([dict(role='user',content=text)],tokenize=False,
                     add_generation_prompt=True)+'The best reply is'
def read(m,s):
    x=loads(qpath(m,s,'input'))
    assert len(x)>0 and len(x)%4==0 and all(isinstance(q,str)for q in x)
    assert loads(qpath(m,s,'proof'))['input']==sha(qpath(m,s,'input'))
    return x
