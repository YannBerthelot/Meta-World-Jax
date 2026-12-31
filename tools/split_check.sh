#!/bin/bash
# tools/curves.py keeps Ajax's split-run contract: a run cut at a chunk
# boundary and resumed in a new process from its checkpoint is the run never
# cut, and evaluating on the way (a train call per evaluation) changes
# nothing. Per task, runs of seed 0 for STEPS (20,000), none cut at SAC's
# learning_starts (10,000):
#   once:  one train call, evaluated at the end;
#   whole: evaluated every EVERY steps (5,000);
#   again: whole again, in another process: the device's determinism, without
#          which the other comparisons cannot hold exactly;
#   split: whole stopped at CUT (15,000, exit 3) and resumed in a new process.
# Each evaluation plays EPISODES episodes (10). The cut falls on an episode
# boundary, as a chunk's end (100,000) does in a real run. The default tasks
# are reach-v3 and drawer-open-v3, whose reset moves the drawer's body in the
# model: Meta-World's side resumes it only through curves.py's ModelFields.
#
# Both sides run on the CPU only. MuJoCo Warp on bob's L40S does not repeat
# itself, even within one process: tools/repeat.py's rows at 4181be3
# (docs/data/repeat-gpu-4181be3-{a,b,c}.jsonl, three processes, three repeats
# each, c with XLA's deterministic ops) differ between repeats in every case,
# push-v3 and reach-v3 with one world first at step 395 of 500 (up to 1.3 mm
# of joint position), with 16 worlds from step 1 (up to 7 cm); on the CPU
# (docs/data/repeat-cpu-4181be3-{a,b}.jsonl) every repeat and both processes
# agree bitwise. In training, with XLA's deterministic ops, reach-v3's
# evaluations at 5,000 steps, before any update, gave 324.00797 and 324.00897
# in two processes. On the GPU no run equals another, so a resumed run cannot
# be told from a broken resume: resuming on the GPU is not checked. The
# checkpoint round trip it would test is the same code on either device.
#
#   PYTHON=.venv/bin/python tools/split_check.sh SIDE DIR [TASK...]
set -u
side=$1 dir=$2
shift 2
tasks=${*:-reach-v3 drawer-open-v3}
python=${PYTHON:-python}
steps=${STEPS:-20000} every=${EVERY:-5000} cut=${CUT:-15000} episodes=${EPISODES:-10}
here=$(cd "$(dirname "$0")" && pwd)
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
failed=0
for task in $tasks; do
    out=$dir/$task
    run() {
        "$python" "$here/curves.py" --side "$side" --task "$task" --seed 0 \
            --steps "$steps" --eval-episodes "$episodes" "$@"
    }
    mkdir -p "$out" && rm -rf "$out"/{once,whole,again,split}.jsonl*
    run --eval-every "$steps" --chunk "$steps" --out "$out/once.jsonl" || exit 1
    for name in whole again; do
        run --eval-every "$every" --chunk "$steps" --out "$out/$name.jsonl" || exit 1
    done
    run --eval-every "$every" --chunk "$cut" --max-chunks 1 --out "$out/split.jsonl"
    [ $? -eq 3 ] || { echo "the first part did not stop at its chunk"; exit 1; }
    run --eval-every "$every" --chunk "$cut" --out "$out/split.jsonl" || exit 1
    "$python" - "$out" "$task" <<'EOF' || failed=1
import json, sys

rows = {
    name: json.loads(open(f"{sys.argv[1]}/{name}.jsonl").readline())
    for name in ("once", "whole", "again", "split")
}
for name, row in rows.items():
    print(sys.argv[2], name, row["chunks"], "chunks:", row["steps"], row["returns"],
          row["success"], row["device"], row["metaworld_mjx"][:9])


def same(a, b, last=False):
    pick = (lambda x: x[-1:]) if last else (lambda x: x)
    return all(pick(rows[a][f]) == pick(rows[b][f]) for f in ("returns", "success"))


checks = {
    "again = whole (determinism)": same("again", "whole"),
    "split = whole": same("split", "whole"),
    "once = whole at the end": same("once", "whole", last=True),
}
print(sys.argv[2], " | ".join(f"{name}: {ok}" for name, ok in checks.items()))
sys.exit(0 if all(checks.values()) else 1)
EOF
done
exit $failed
