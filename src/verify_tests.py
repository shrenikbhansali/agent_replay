import unittest
import sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
sys.path.insert(1,str(root.parent/'autoresearch'))
if __name__=='__main__':
    suite=unittest.TestLoader().discover(str(root/'tests'))
    raise SystemExit(int(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()))
