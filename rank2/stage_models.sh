#!/usr/bin/env bash
set -euo pipefail
for key in "$@"; do python3 -m rank2.weights "$key" --weights; done
