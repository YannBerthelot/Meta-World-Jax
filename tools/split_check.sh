#!/bin/bash
# tools/curves.py keeps Ajax's split-run contract: a run cut at a chunk
# boundary and resumed in a new process from its checkpoint is the run never
# cut, and evaluating on the way (a train call per evaluation) changes
# nothing. Three 20,000-step runs of seed 0, none cut at SAC's learning_starts
# (10,000):
#   once:  one train call, evaluated at the end;
#   whole: evaluated every 5,000 steps (the cuts at 5,000, 15,000, 20,000);
#   split: the same, stopped at 15,000 (exit 3) and resumed in a new process.
#
#   PYTHON=.venv/bin/python tools/split_check.sh SIDE TASK DIR
set -u
side=$1 task=$2 dir=$3
python=${PYTHON:-python}
here=$(cd "$(dirname "$0")" && pwd)
run() {
    "$python" "$here/curves.py" --side "$side" --task "$task" --seed 0 \
        --steps 20000 "$@"
}
mkdir -p "$dir" && rm -rf "$dir"/{once,whole,split}.jsonl*
run --eval-every 20000 --chunk 20000 --out "$dir/once.jsonl" || exit 1
run --eval-every 5000 --chunk 20000 --out "$dir/whole.jsonl" || exit 1
run --eval-every 5000 --chunk 15000 --max-chunks 1 --out "$dir/split.jsonl"
[ $? -eq 3 ] || { echo "the first part did not stop at its chunk"; exit 1; }
run --eval-every 5000 --chunk 15000 --out "$dir/split.jsonl" || exit 1
"$python" - "$dir" <<'EOF'
import json, sys

rows = {
    name: json.loads(open(f"{sys.argv[1]}/{name}.jsonl").readline())
    for name in ("once", "whole", "split")
}
for name, row in rows.items():
    print(name, row["chunks"], "chunks:", row["steps"], row["returns"], row["success"])
fields = ("steps", "returns", "success")
same = all(rows["whole"][f] == rows["split"][f] for f in fields)
last = all(rows["once"][f][-1] == rows["whole"][f][-1] for f in fields)
print("split = whole:", same, "| once = whole at the end:", last)
sys.exit(0 if same and last else 1)
EOF
