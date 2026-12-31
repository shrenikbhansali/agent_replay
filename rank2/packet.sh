#!/usr/bin/env bash
set -eu -o pipefail
dir="reviews/rank2/$1"
paper=paper/ranking-decision
[[ "$1" =~ ^draft-v[1-9][0-9]*$ && ! -e "$dir" ]]
git diff --quiet HEAD -- "$paper"
(cd "$paper" && cmp build/main.pdf paper.pdf && python3 -B audit.py)
mkdir "$dir"
cp reviews/v4/REVIEWER.md "$dir/ROLE.md"
cat >>"$dir/ROLE.md" <<'EOF'

You are the first reader of this long paper. Pay particular attention to how the argument connects theoretical claims, data and recommendations for practitioners. Distinguish what you verified from the supplied pages from anything that would require supplementary code. Your recommendation should reflect the paper in front of you.
EOF
cat >"$dir/REQUEST.md" <<'EOF'
Please review this anonymous ACL submission. Rendered images show the first eight pages. Extracted text below covers the entire manuscript, including all appendices. Mathematical expressions and tables can lose formatting during extraction. No separate code archive accompanies this review.

EOF
pdftotext -raw "$paper/paper.pdf" - >>"$dir/REQUEST.md"
pdftoppm -r 135 -jpeg -jpegopt quality=87 -f 1 -l 8 "$paper/paper.pdf" "$dir/p"
if grep -iEq 'sbhansali|shrenik|/storage/ice|\.bench/|research-acl-ranking|Claude|Codex' "$dir/REQUEST.md"; then echo 'Check manuscript anonymization'; exit 1; fi
[[ $(find "$dir" -name 'p-*.jpg'|wc -l) == 8 ]]
{
  echo "# Frozen review version"
  echo
  echo "Manuscript revision $(git rev-parse HEAD). The reviewers receive only the role, the extracted request and the eight rendered pages. The PDF and all source files are retained at that revision."
  echo
  echo '~~~bash'
  echo "git show $(git rev-parse HEAD):$paper/paper.pdf > /tmp/$1.pdf"
  echo '~~~'
  echo
  echo '~~~'
  sha256sum "$paper/paper.pdf" "$dir"/{ROLE.md,REQUEST.md,p-*.jpg}
  echo '~~~'
} >"$dir/VERSION.md"
