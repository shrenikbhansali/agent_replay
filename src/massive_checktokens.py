from massive_data import ROOT
import string
from transformers import AutoTokenizer
for name in ('smol17','zd','olmo7'):
    t=AutoTokenizer.from_pretrained(ROOT/'models'/name,local_files_only=True,trust_remote_code=False)
    print(name,t.pad_token_id,t.bos_token_id,t.eos_token_id)
    v='Instructions: choose one class.\nRequest: yes\nAnswer:'
    enc=lambda x:t.encode(x,add_special_tokens=False)
    for lead in (' ',''):
        ids=[];works=[]
        for c in string.ascii_uppercase[:18]:
            ans=lead+c
            ids.append(enc(ans))
            works.append(enc(v+ans)==enc(v)+enc(ans))
        print(name,repr(lead),ids,all(works),enc(v+' A')[len(enc(v)):])

