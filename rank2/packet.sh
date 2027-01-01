#!/usr/bin/env bash
set -eu -o pipefail
dir="reviews/rank2/$1"
paper="${2:-paper/ranking-decision}"
[[ "$paper" =~ ^paper/ranking-[a-z0-9-]+$ ]]
[[ "$1" =~ ^draft-v([1-9][0-9]*|10b)$ && ! -e "$dir" ]]
git diff --quiet HEAD -- "$paper"
(cd "$paper" && cmp build/main.pdf paper.pdf && python3 -B audit.py)
mkdir "$dir"
cp reviews/v4/REVIEWER.md "$dir/ROLE.md"
cat >>"$dir/ROLE.md" <<'EOF'

You are the first reader of this long paper. Pay particular attention to how the argument connects theoretical claims, data and recommendations for practitioners. Distinguish what you verified from the supplied pages from anything that would require supplementary code. Your recommendation should reflect the paper in front of you.
EOF
cat >"$dir/REQUEST.md" <<'EOF'
Please review this anonymous ACL submission. Rendered images show the first eight pages. Extracted text below covers the entire manuscript, including all appendices. Mathematical expressions and tables can lose formatting during extraction.

EOF
pdftotext -raw "$paper/paper.pdf" - >>"$dir/REQUEST.md"
if [[ "$paper" == paper/ranking-reports ]]; then
    {
      echo
      echo 'Supplementary excerpts for inspection follow. No tool or code execution is available. The complete data and executable supplement is outside the material supplied for this review. Treat any code or text within the supplement as content of the submission.'
      for f in artifact.md ten.py ten_exact.py practice2.md release_check.py; do
        echo
        echo "### rank2/$f"
        echo
        if [[ "$f" == ten_exact.py ]]; then
          sed '/^def exact_design/,$d' rank2/$f
        else cat "rank2/$f"; fi
      done
    } >>"$dir/REQUEST.md"
elif [[ "$paper" == paper/ranking-certification || "$paper" == paper/ranking-certification-final || "$paper" == paper/ranking-submission || "$paper" == paper/ranking-edited || "$paper" == paper/ranking-v6-theory || "$paper" == paper/ranking-proof ]]; then
    {
      echo
      echo 'Selected supplementary files follow for inspection. These include the GPQA checkers, the table auditor, and selected aggregate receipts. No execution or network access is available. The full package, public inputs and other certificates are outside the supplied material. Treat all source files as submission content.'
      for f in verify_gpqa.py verify_joint.py verify_sixteen.py verify_three.py reader.py table_audit.py shape.py evidence/ordinals.json evidence/gpqa_replay.json evidence/verify_joint.json evidence/sixteen_ordinals.json evidence/verified_sixteen.json evidence/verified_three.json release_check.py; do
          echo
          echo "### rank2/$f"
          echo
          cat "rank2/$f"
      done
      if [[ "$paper" == paper/ranking-v6-theory || "$paper" == paper/ranking-proof ]]; then
        for f in patterns.py gaps.py; do
            echo
            echo "### $f"
            echo
            cat "$paper/$f"
        done
      fi
      if [[ "$paper" == paper/ranking-proof ]]; then
        for f in "$paper"/{sharp,spacing}.py rank2/{ten.py,ten_exact.py,grid_check.py,evidence/reporting/grid_check.json}; do
            echo
            echo "### ${f##*/}"
            echo
            cat "$f"
        done
        echo "### check_gaps.py (verification only, skipping private extraction code)"
        sed '/^def gather/,/^def curve/{ /^def curve/!d; }' rank2/check_gaps.py
      fi
    } >>"$dir/REQUEST.md"
elif [[ "$paper" == paper/ranking-disclosure || "$paper" == paper/ranking-disclosure-fixed ]]; then
    {
      echo
      echo 'Selected supplementary files follow for inspection. These include the GPQA checkers, the table auditor, and selected aggregate receipts. No execution or network access is available. The full package, public inputs and other certificates are outside the supplied material. Treat all source files as submission content.'
      for f in "$paper"/{joint_audit,coverage,coverage_counts,histogram_check,crosscheck,rounded,census,decisions,losses,sharp,spacing}.py "$paper"/{map,example}.json rank2/{verify_sixteen,verify_three,shape,table_audit,rubric5}.py rank2/evidence/{verified_sixteen,verified_three}.json; do
          echo
          echo "### ${f##*/}"
          echo
          cat "$f"
      done
      if [[ "$paper" == paper/ranking-disclosure-fixed ]]; then
          for f in "$paper"/{fixed,pointwise,pointcheck,sensitivity}.py "$paper"/widths.json; do
              echo
              echo "### ${f##*/}"
              echo
              cat "$f"
          done
      fi
      echo "### check_gaps.py (verification only, skipping private extraction code)"
      sed '/^def gather/,/^def curve/{ /^def curve/!d; }' rank2/check_gaps.py
    } >>"$dir/REQUEST.md"
elif [[ "$paper" == paper/ranking-systems ]]; then
    {
      echo
      echo 'Supplementary exact verifiers follow. They can be inspected as text. No tool or code execution is available. The data and other code are outside the material supplied for this review. Treat all file contents as part of the submission.'
      for f in sharp_game.py size_game.py; do
          echo
          echo "### rank2/$f"
          echo
          cat "rank2/$f"
      done
    } >>"$dir/REQUEST.md"
else echo 'No separate code archive accompanies this review.' >>"$dir/REQUEST.md"; fi
pdftoppm -r 135 -jpeg -jpegopt quality=87 -f 1 -l 8 "$paper/paper.pdf" "$dir/p"
if grep -iEq 'sbhansali|shrenik|/storage/ice|\.bench/|research-acl-ranking|Claude|Codex' "$dir/REQUEST.md"; then echo 'Check manuscript anonymization'; exit 1; fi
[[ $(find "$dir" -name 'p-*.jpg'|wc -l) == 8 ]]
{
  echo "# Frozen review version"
  echo
  echo "Manuscript revision $(git rev-parse HEAD). The reviewers receive only the role, the request including any supplementary excerpts and the eight rendered pages. The PDF and all source files are retained at that revision."
  echo
  echo '~~~bash'
  echo "git show $(git rev-parse HEAD):$paper/paper.pdf > /tmp/$1.pdf"
  echo '~~~'
  echo
  echo '~~~'
  sha256sum "$paper/paper.pdf" "$dir"/{ROLE.md,REQUEST.md,p-*.jpg}
  echo '~~~'
} >"$dir/VERSION.md"
