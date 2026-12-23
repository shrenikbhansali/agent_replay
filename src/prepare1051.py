"""Verify full training and evaluation tokenization for the four optional 94303 histories."""
import sys
import parent943
import wide956
if __name__=="__main__":
    m=sys.argv[1]
    assert m in ("o332","olmo13","phi14","ms24")
    if m in ("phi14","ms24"):wide956.register()
    parent943.pre("94303",m)
    print("passed",m,flush=True)
