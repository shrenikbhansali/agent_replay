"""Immutable model and chat template inventory for the crossed evidence test."""
import json,os,sys
from pathlib import Path
from rank2.acquire import ROOT,sha
from rank2 import direct_encode as lm,hotpot_stage as s
from rank2.rbench_encode import atomic

GEN={
    "gr8":("ibm-granite/granite-3.3-8b-instruct","granite"),
    "o37":("allenai/Olmo-3-7B-Instruct","olmo3"),
    "olmo7":("allenai/OLMo-2-1124-7B-Instruct","olmo2"),
    "olmo13":("allenai/OLMo-2-1124-13B-Instruct","olmo2"),
    "phi14":("microsoft/phi-4","phi3"),
    "qwen3":("Qwen/Qwen3-8B","qwen3"),
    "smol17":("HuggingFaceTB/SmolLM2-1.7B-Instruct","llama"),
    "zd":("HuggingFaceH4/zephyr-7b-beta","mistral")}
MODELS={**GEN,**lm.MODELS}
DEST=s.BASE/"hotpot"
TASKS=list(MODELS)
PUBLIC=ROOT/"rank2/evidence"


def path(tag):
    assert tag in MODELS
    return PUBLIC/f"hotpot_model_{tag}.json"


def freeze(tok,tag):
    """Preserve the native chat template and set the experiment date explicitly."""
    orig=tok.chat_template
    assert isinstance(orig,str) and orig
    if tag=="gr8":
        key="strftime_now('%B %d, %Y')"
        assert orig.count(key)==1
        tok.chat_template=orig.replace(key,"'December 31, 2026'")
    if tag=="ms24":
        key='strftime_now("%Y-%m-%d")'
        assert orig.count(key)==1
        tok.chat_template=orig.replace(key,'"2026-12-31"')
    assert "strftime_now" not in tok.chat_template
    return orig


def settings(tag):
    return {"enable_thinking":False} if tag in ("qwen3","q314") else {}


def home(tag):
    assert __debug__ and tag in MODELS
    return ROOT/"models"/tag


def template(tag):
    import transformers,tokenizers
    dest=home(tag)
    tok=transformers.AutoTokenizer.from_pretrained(dest,local_files_only=True,trust_remote_code=False)
    before=freeze(tok,tag)
    cfg=json.loads((dest/"config.json").read_bytes())
    assert cfg["model_type"]==MODELS[tag][1]
    g=json.loads((dest/"generation_config.json").read_bytes())
    eos=g.get("eos_token_id",cfg["eos_token_id"])
    eos=sorted(set([tok.eos_token_id]+(eos if isinstance(eos,list) else [eos])))
    pad=tok.pad_token_id
    if pad is None:
        pad=tok.eos_token_id
    vocab=int(cfg["vocab_size"])
    assert all(isinstance(k,int) and 0<=k<vocab for k in [pad]+eos)
    prompt=[dict(role="user",content="Name an ocean.")]
    info=tok.apply_chat_template(prompt,add_generation_prompt=True,tokenize=False,**settings(tag))
    ids=tok.apply_chat_template(prompt,add_generation_prompt=True,tokenize=True,**settings(tag))
    assert tok(info,add_special_tokens=False)["input_ids"]==ids
    assert 0<=min(ids)<=max(ids)<vocab and len(ids)>4
    meta=dict(tag=tag,repo=MODELS[tag][0],architecture=cfg["model_type"],vocab=vocab,
              limit=cfg["max_position_embeddings"],eos=eos,pad=pad,raw_template=lm.hexsum(before),
              fixed_template=lm.hexsum(tok.chat_template),backend=lm.hexsum(tok.backend_tokenizer.to_str()),
              fixture=lm.hexsum(str(ids)),versions=[transformers.__version__,tokenizers.__version__])
    return tok,meta


def files(tag,full):
    dest=home(tag)
    assets=sorted(p for p in dest.iterdir() if p.suffix in (".txt",".jinja",".json",".model"))
    weights=sorted(dest.glob("*.safetensors"))
    assert weights
    idx=dest/"model.safetensors.index.json"
    if idx.is_file():
        assert {p.name for p in weights}==set(json.loads(idx.read_text())["weight_map"].values())
    else:
        assert [p.name for p in weights]==["model.safetensors"]
    def note(p):
        info=p.stat()
        return lm.hexsum(json.dumps([info.st_ino,info.st_size,info.st_mtime_ns]))
    out=dict(assets={p.name:sha(p) for p in assets},tags={p.name:note(p) for p in weights},
             sizes={p.name:p.stat().st_size for p in weights})
    if full:
        out["hashes"]={p.name:sha(p) for p in weights}
    return out


def pins(tag):
    paths=[Path(__file__),s.PLAN]
    if tag in lm.MODELS:
        paths += [lm.manifest(tag)]
    return {str(p.resolve().relative_to(ROOT)):sha(p) for p in paths}


def verify(tag,filename=None):
    src=json.loads((filename or path(tag)).read_bytes())
    assert src["pins"]==pins(tag)
    assert src["meta"]["tag"]==tag and src["meta"]["repo"]==MODELS[tag][0]
    live=files(tag,False)
    proof=src["model"]
    assert live["assets"]==proof["assets"] and live["sizes"]==proof["sizes"]
    if live["tags"]!=proof["tags"]:
        assert files(tag,True)["hashes"]==proof["hashes"]
    return src


def main(*tags):
    for tag in tags:
        _,meta=template(tag)
        m=files(tag,tag not in lm.MODELS)
        if tag in lm.MODELS:
            proof=json.loads(lm.manifest(tag).read_bytes())["model"]
            assert m["tags"]==proof["tags"] and m["assets"]==proof["assets"]
            m["hashes"]=proof["hashes"]
        assert set(m["hashes"])==set(m["sizes"])
        job=os.environ["SLURM_JOB_ID"]
        target=s.BASE/job/path(tag).name
        atomic(target,dict(job=job,pins=pins(tag),meta=meta,model=m))
        verify(tag,target)
        print("PASS",tag,meta["architecture"],sum(m["sizes"].values()),flush=True)


if __name__=="__main__":
    main(*sys.argv[1:])
