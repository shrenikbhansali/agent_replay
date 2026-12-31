"""Match rank2.rbench_score's explicit padding for the Tülu model only."""
import json,sys
from rank2 import helm_score as s

def run(*parts):
    import torch,transformers
    tag='tulu'
    manifest=json.loads(s.e.target(tag).read_text())
    pad=manifest['tokenizer']['pad']
    assert pad==128256==manifest['token']['pad']
    torch.manual_seed(s.e.SEED)
    with torch.inference_mode():
        model=s.infer.load_model(tag)
        assert model.config.pad_token_id is None and model.config.vocab_size>pad
        model.config.pad_token_id=pad
        print('Tulu pad from authenticated tokenizer',pad,flush=True)
        s.process(tag,model,*map(int,parts))
        print('peak',torch.cuda.max_memory_allocated(),torch.__version__,transformers.__version__)
if __name__=='__main__':run(*sys.argv[1:])
