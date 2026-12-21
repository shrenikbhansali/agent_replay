"""Public 13B checkpoints for the three-way quota study. No remote code."""
import qa_inventory as inv
import model_fetch as sf
import qa_fetch as raw
from stats_io import *

MODELS={'olmo13':'allenai/OLMo-2-1124-13B-Instruct','olmo13d':'allenai/OLMo-2-1124-13B-DPO',
        'olmo13s':'allenai/OLMo-2-1124-13B-SFT'}
P=ROOT/'env/cohort_raw.json'


def pin():
    inv.models.update(MODELS)
    pins=load(P) if P.exists() else {}
    for k in MODELS:
        if k not in pins:pins[k]=inv.check(k)[1]
        assert pins[k]['license']=='apache-2.0' and pins[k]['repo']==MODELS[k]
    if not P.exists():P.write_text(json.dumps(pins,indent=2)+'\n')
    for k,d in pins.items():
        print(k,[(f['rfilename'],f['size']) for f in d['files'] if f['size']<5000000])
    return pins


if __name__=='__main__':
    raw.PINS=pin()
    for k in sys.argv[1:]:
        a=raw.PINS[k]
        if any(v['rfilename'].endswith('.safetensors') for v in a['files']):
            sf.MODELS[k]=(a['repo'],a['revision'])
            sf.download(k)
        else:raw.fetch(k)
