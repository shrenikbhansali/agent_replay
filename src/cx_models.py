"""Project-local pinned ungated model downloads for this campaign. No model code."""
import sys
import model_fetch as loader

PIN={
  "o37":("allenai/Olmo-3-7B-Instruct","6e5971d9eba42665f5bd5a0fcf047f299ce1dccc"),
  "o332":("allenai/Olmo-3.1-32B-Instruct","ac0587e4a7744a551c059d8cd17ba220bc940dae"),
  "gr8":("ibm-granite/granite-3.3-8b-instruct","51dd4bc2ade4059a6bd87649d68aa11e4fb2529b"),
}
if __name__=="__main__":
    key=sys.argv[1]
    loader.MODELS[key]=PIN[key]
    loader.download(key)

