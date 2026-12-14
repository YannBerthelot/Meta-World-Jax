#!/bin/bash
# tools/curves.py keeps Ajax's split-run contract: a run cut at a chunk
# boundary and resumed in a new process from its checkpoint is the run never
# cut, and evaluating on the way (a train call per evaluation) changes
# nothing. Runs of seed 0 for STEPS (20,000), none cut at SAC's
# learning_starts (10,000):
#   once:  one train call, evaluated at the end;
#   whole: evaluated every EVERY steps (5,000);
#   again: whole again, in another process: the device's determinism, without
#          which the other comparisons cannot hold exactly;
#   split: whole stopped at CUT (15,000, exit 3) and resumed in a new process.
# Each evaluation plays EPISODES episodes (10).
#
#   PYTHON=.venv/bin/python tools/split_check.sh SIDE TASK DIR
set -u
side=$1 task=$2 dir=$3
python=${PYTHON:-python}
steps=${STEPS:-20000} every=${EVERY:-5000} cut=${CUT:-15000} episodes=${EPISODES:-10}
here=$(cd "$(dirname "$0")" && pwd)
run() {
    "$python" "$here/curves.py" --side "$side" --task "$task" --seed 0 \
        --steps "$steps" --eval-episodes "$episodes" "$@"
}
mkdir -p "$dir" && rm -rf "$dir"/{once,whole,again,split}.jsonl*
run --eval-every "$steps" --chunk "$steps" --out "$dir/once.jsonl" || exit 1
for name in whole again; do
    run --eval-every "$every" --chunk "$steps" --out "$dir/$name.jsonl" || exit 1
done
run --eval-every "$every" --chunk "$cut" --max-chunks 1 --out "$dir/split.jsonl"
[ $? -eq 3 ] || { echo "the first part did not stop at its chunk"; exit 1; }
run --eval-every "$every" --chunk "$cut" --out "$dir/split.jsonl" || exit 1
"$python" - "$dir" <<'EOF'
import json, sys

rows = {
    name: json.loads(open(f"{sys.argv[1]}/{name}.jsonl").readline())
    for name in ("once", "whole", "again", "split")
}
for name, row in rows.items():
    print(name, row["chunks"], "chunks:", row["steps"], row["returns"], row["success"])


def same(a, b, last=False):
    pick = (lambda x: x[-1:]) if last else (lambda x: x)
    return all(pick(rows[a][f]) == pick(rows[b][f]) for f in ("returns", "success"))


checks = {
    "again = whole (determinism)": same("again", "whole"),
    "split = whole": same("split", "whole"),
    "once = whole at the end": same("once", "whole", last=True),
}
print(" | ".join(f"{name}: {ok}" for name, ok in checks.items()))
sys.exit(0 if all(checks.values()) else 1)
EOF
