"""Inspect the contextual object boundary in a SentencePiece tokenizer."""
import sqlite3
from input863 import *
tok=t.tokenizer('zd')
names,train=stream.old.state(3)[:2]
short=[' {',' {}',' {"']
for k in short+['tool'+s for s in short]+['tool {"x":"a"}']:
    y=tok.encode(k,add_special_tokens=False);print(repr(k),y,tok.convert_ids_to_tokens(y))
c=collections.Counter()
for item in train:
    x=tok.encode(item['action'],add_special_tokens=False)
    y=tok.encode(stream.old.call(item),add_special_tokens=False)
    assert y[:len(x)]==x
    c.update(tok.convert_ids_to_tokens(y[len(x):len(x)+1]))
print(c)
