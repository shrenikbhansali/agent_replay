"""ICE CPU acceptance before probing saved student adapters."""

import unittest
from test_v4_replay import ReplayTest
from v4.recombine import fixture

if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ReplayTest)
    assert unittest.TextTestRunner().run(suite).wasSuccessful()
    fixture()
