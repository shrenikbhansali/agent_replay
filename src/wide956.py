"""956 launcher. Correct Tekken regex before first Mistral fit."""
import sys
from pathlib import Path
import cxwide as w
from cxwide import c,ROOT

KNOWN=False
def register():
    global KNOWN
    if KNOWN:return
    w.register()
    basefiles=c.basefiles
    saved=c.get_tokenizer
    def files(m):
        return [*basefiles(m),*([Path(__file__)] if m in w.EXTRA else [])]
    def tokenizer(m):
        if m!="ms24":return saved(m)
        from transformers import AutoTokenizer
        t=AutoTokenizer.from_pretrained(str(ROOT/"models"/m),local_files_only=True,
                                        trust_remote_code=False,fix_mistral_regex=True)
        assert t.fix_mistral_regex is True
        if t.pad_token_id is None:t.pad_token=t.eos_token
        return t
    c.basefiles=files
    c.get_tokenizer=tokenizer
    KNOWN=True
if __name__=="__main__":
    register()
    w.main(*sys.argv[1:])
