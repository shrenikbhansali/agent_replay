# Display of the rehearsal order

The two initial Identity workers in cx542, GPU jobs 7886730 and 7886732, stopped after reproducing the original batches and before training. Their progress message referenced the old metadata format from 1067. [Revision](../src/ordering1079b.py) displays the original and new step fingerprints and runs this message in preflight. No training or scoring change. The original worker and records of both exits remain available.
