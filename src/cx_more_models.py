"""Second family check. Only pinned, public, ungated safetensors and tokenizer data."""
import sys
import model_fetch as fetch
PIN={
 "ms24":("mistralai/Mistral-Small-24B-Instruct-2501","8f4e4ef338fcc155464a42e15580e27a3bc91dd9"),
 "phi14":("microsoft/phi-4","2db69c1c3e91a05d2c64a3185acfbaf36f744e25")
}
if __name__=="__main__":
    key=sys.argv[1]
    assert not (fetch.ROOT/"env"/(key+".json")).exists()
    fetch.MODELS[key]=PIN[key]
    fetch.download(key)
