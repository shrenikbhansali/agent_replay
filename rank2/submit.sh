#!/usr/bin/env bash
# Run from repository root. Submit exactly one bounded job per invocation.
set -euo pipefail
umask 077
[[ $(git branch --show-current) == acl-v4-ranking && $# -ge 5 ]]
tag="rank2-$1"; cpus="$2"; minutes="$3"; mem="$4"; shift 4
[[ $tag =~ ^rank2-[a-z0-9-]+$ && "$minutes" =~ ^[1-9][0-9]*$ ]]
[[ $(date -u +%s) -lt $(date -u -d '2027-01-01 09:30 UTC' +%s) ]] || { echo "Campaign ended"; exit 2; }
dir=.bench/rank2/logs
mkdir -p "$dir"
q=$(squeue -r -h -u "$USER" -o '%i|%j|%T|%P|%b|%l|%L|%N')
printf '%s\n' "$q" >"$dir/$tag-$(date +%s).queue"
n=$(grep -c '|' <<< "$q" || true)
echo "User jobs: $n"
if (( n >= 46 )) || grep -Eq '\|v4-award-tick-[^|]*\|(RUNNING|CONFIGURING|COMPLETING)\|' <<< "$q" || grep -Fq "|$tag|" <<< "$q"; then
  echo "Deferring, shared queue in use or job name in flight"; exit 3
fi
args=(--partition=ice-cpu)
# Exact dense ordering hashes can depend on the BLAS implementation.
# Use the same CPU family as the lock and the successful reproduction.
case "$tag" in
  rank2-id-platform-amd) args+=(--constraint=epyc7513) ;;
  rank2-id-*|rank2-identity-*) args+=(--constraint=intel) ;;
esac
if [[ -n "${RANK_GPU:-}" ]]; then
  [[ "$RANK_GPU" == h100 || "$RANK_GPU" == h200 ]]
  # Avoid further contention while several of our loaders share a node.
  busy=$(awk -F'|' '$2~/^rank2-/ && $3=="RUNNING" && $5~/gpu:/ && $8~/^atl[0-9-]+$/ {x[$8]++} END{for(k in x)if(x[k]>=3)printf ",%s",k}' <<< "$q")
  # Slow outliers in 8146574, 8147616, 8147291, 8147595, 8147948, 8148254 and 8148826. Avoid on subsequent slices.
  busy+=",atl1-1-03-011-3-0,atl1-1-03-015-16-0,atl1-1-03-015-30-0,atl1-1-03-014-30-0,atl1-1-03-013-26-0,atl1-1-03-017-30-0"
  args=(--partition=coe-gpu --exclude=atl1-1-03-011-13-0,atl1-1-03-014-16-0,atl1-1-03-015-2-0,atl1-1-03-015-9-0,atl1-1-03-014-2-0,atl1-1-03-011-28-0,atl1-1-03-014-9-0,atl1-1-03-018-2-0,atl1-1-03-015-23-0"$busy" --gres="gpu:$RANK_GPU:1")
  # Conservatively include pending jobs of our own. Leave slack for concurrent starts.
  mins=$(awk -F'|' '/gpu:/ && ($3!="PENDING" || $2~/^rank2-/) {
    k=split($5,t,":"); d=split($7,a,":"); if(d>3 || d<2 || a[1]~/[^0-9]/ || t[k]!~/^[0-9]+$/)exit 1
    total+=t[k]*(a[d-1]+(a[d]>0)+(d==3?60*a[1]:0))
  } END{print total+0}' <<< "$q")
  echo "Active and rank2 pending GPU-minutes: $mins"
  if (( mins + minutes > 1870 )); then echo "Deferring, shared GPU budget in use"; exit 3; fi
fi
stamp=$(date -u +%FT%TZ)
echo "$stamp $tag $(git rev-parse HEAD) $*" >> "$dir/submissions"
job=$(sbatch --parsable --qos=coe-ice "${args[@]}" --account=ece --job-name="$tag" --nodes=1 --ntasks=1 --cpus-per-task="$cpus" --mem="$mem" --time="$minutes" --chdir="$PWD" --output="$PWD/$dir/%x-%j.log" --export=ALL "$@")
echo "$stamp $tag $job" | tee -a "$dir/submissions"
