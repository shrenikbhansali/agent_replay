"""Check all action letter interfaces before running the GPU pilot."""
from grid507 import *
from transformers import AutoTokenizer
def main():
    print('sources',len(sources()))
    for m in MODELS:
        tr=AutoTokenizer.from_pretrained(str(ROOT/'models'/m),trust_remote_code=False,local_files_only=True)
        ids=[tr.encode(z,add_special_tokens=False)for z in table(m)]
        print(m,ids[:3],len(set(map(tuple,ids))),max(map(len,ids)))
        assert all(len(y)==1 for y in ids)and len(set(map(tuple,ids)))==26
        suffix(tr,m,[y[0]for y in ids])
    print('OK')
if __name__=='__main__':main()
