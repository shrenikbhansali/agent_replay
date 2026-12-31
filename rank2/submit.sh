#!/usr/bin/env bash
# Run from repository root. Submit exactly one bounded CPU job per invocation.
set -euo pipefail
umask 077
[[ $(git branch --show-current) == acl-v4-ranking && $# -ge 5 ]]
tag="rank2-$1"; cpus="$2"; minutes="$3"; mem="$4"; shift 4
[[ $tag =~ ^rank2-[a-z0-9-]+$ && "$minutes" =~ ^[1-9][0-9]*$ ]]
[[ $(date -u +%s) -lt $(date -u -d '2027-01-01 09:30 UTC' +%s) ]] || { echo "Campaign ended"; exit 2; }
dir=.bench/rank2/logs
mkdir -p "$dir"
q=$(squeue -r -h -u "$USER" -o '%i|%j|%T|%P|%b|%l')
printf '%s\n' "$q" >"$dir/$tag-$(date +%s).queue"
n=$(grep -c '|' <<< "$q" || true)
echo "User jobs: $n"
if (( n >= 46 )) || grep -Eq '\|v4-award-tick-[^|]*\|(RUNNING|CONFIGURING|COMPLETING)\|' <<< "$q" || grep -Fq "|$tag|" <<< "$q"; then
  echo "Deferring, shared queue in use or job name in flight"; exit 3
fi
stamp=$(date -u +%FT%TZ)
echo "$stamp $tag $(git rev-parse HEAD) $*" >> "$dir/submissions"
job=$(sbatch --parsable --partition=ice-cpu --account=ece --job-name="$tag" --nodes=1 --ntasks=1 --cpus-per-task="$cpus" --mem="$mem" --time="$minutes" --chdir="$PWD" --output="$PWD/$dir/%x-%j.log" --export=ALL "$@")
echo "$stamp $tag $job" | tee -a "$dir/submissions"
