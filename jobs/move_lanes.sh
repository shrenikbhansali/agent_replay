#!/bin/bash
# Only this session's independent jobs. Move training to newly freed lanes.
set -eux
scontrol update JobId=7758959 Dependency=afterany:7758893
scontrol update JobId=7758960 Dependency=afterany:7758896
scontrol update JobId=7758894 Dependency=afterany:7758895
