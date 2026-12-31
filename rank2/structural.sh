#!/usr/bin/env bash
set -eu
rc=0
for d in quant rb strict ace; do
   python3 -m rank2.structure "$d" || rc=1
done
exit "$rc"
