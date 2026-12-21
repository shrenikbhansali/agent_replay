"""Inventory availability and license metadata. No benchmark labels or results."""
from qa_inventory import *
import qa_inventory as inv
inv.models.clear()
inv.datasets.clear()
inv.models.update(zs='HuggingFaceH4/mistral-7b-sft-beta',zd='HuggingFaceH4/zephyr-7b-beta')
inv.datasets.update(race='ehovy/race',sciq='allenai/sciq',csqa='tau/commonsense_qa',
                    social='allenai/social_i_qa',swag='allenai/swag',snli='stanfordnlp/snli',
                    anli='facebook/anli',dream='Yale-LILY/dream')
if __name__=='__main__':
    path=ROOT/'env/pros_raw.json'
    pins=load(path) if path.exists() else {}
    def fetch(k):
        try:return inv.check(k)
        except Exception as e:print('failed',k,str(e)[:200]);return k,None
    with ThreadPoolExecutor(3) as pool:
        for k,rec in pool.map(fetch,[k for k in [*inv.models,*inv.datasets] if k not in pins]):
            if rec:pins[k]=rec
    path.write_text(json.dumps(pins,indent=2)+'\n')
