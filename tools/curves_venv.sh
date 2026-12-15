#!/bin/bash
# The learning runs' own clone and venv, pinned: metaworld-mjx checked out at
# COMMIT (detached) in DIR, its lock synced with the cuda and playground
# groups, plus Ajax installed from git at AJAX (not editable: no later
# checkout reaches the runs). gymnax, which Ajax needs, caps jax below 0.12
# and gymnasium below 1.4, so those two (and jax's CUDA plugin) leave the
# lock: the venv runs jax 0.11.2 and gymnasium 1.3.0 where the lock has 0.12.1
# and 1.4.0. Every
# package that decides physics (mujoco, mujoco-mjx, warp-lang, metaworld,
# numpy) stays at the lock's version, as a constraint. tools/curves.py records
# the versions it ran on in every row. Run the venv's python directly: `uv run`
# there would sync jax back to the lock.
#
#   UV=uv tools/curves_venv.sh COMMIT DIR [AJAX]
set -euo pipefail
commit=$1 dir=$2 ajax=${3:-797923aa6d6d0e180f964304d8f75db5c5567c46}
uv=${UV:-uv}
[ -e "$dir" ] && { echo "$dir exists: a pinned clone is made once"; exit 1; }
git clone -q https://github.com/YannBerthelot/Meta-World-Jax.git "$dir"
git -C "$dir" checkout -q --detach "$commit"
cd "$dir"
"$uv" sync -q --frozen --group cuda --group playground
py=.venv/bin/python pins=.venv/lock-pins.txt
"$uv" pip freeze --python $py | grep -iE \
    "^(mujoco|mujoco-mjx|warp-lang|metaworld|numpy|flax|brax|playground|ml-collections|orbax-checkpoint)==" > $pins
"$uv" pip install -q --python $py -c $pins \
    "ajax-rl @ git+https://github.com/YannBerthelot/Ajax.git@$ajax"
jax=$($py -c "from importlib.metadata import version; print(version('jax'))")
"$uv" pip install -q --python $py -c $pins "jax[cuda12]==$jax"
"$uv" pip freeze --python $py | grep -iE "^(jax|jaxlib|gymnasium|gymnax|ajax-rl|mujoco|warp-lang|metaworld)[ =@]"
$py -c "import ajax, metaworld_mjx, mujoco_playground; print(metaworld_mjx.__file__)"
[ -z "$(git status --porcelain)" ] || { git status --porcelain; exit 1; }
echo "pinned: $(git rev-parse HEAD) in $dir"
