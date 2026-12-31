#!/bin/bash
set -eu
python3 -m unittest rank2.test_replay rank2.test_utility rank2.test_exact_grade rank2.theory_test
