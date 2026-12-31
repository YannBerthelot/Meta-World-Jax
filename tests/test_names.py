"""Every geom, site, body and joint a task looks up by name exists in its model.

mj_name2id returns -1 for a missing name, and index -1 silently reads the
model's last element; stick-push and stick-pull once observed a static geom's
orientation that way.
"""

import re
from pathlib import Path

import mujoco
import pytest

import metaworld_mjx

ENVS = Path(metaworld_mjx.__file__).parent / "envs"
ASSETS = Path(metaworld_mjx.__file__).parent / "assets" / "sawyer_xyz"
KINDS = {
    "geom": mujoco.mjtObj.mjOBJ_GEOM,
    "site": mujoco.mjtObj.mjOBJ_SITE,
    "body": mujoco.mjtObj.mjOBJ_BODY,
    "joint": mujoco.mjtObj.mjOBJ_JOINT,
}
FILES = sorted(p for p in ENVS.glob("sawyer_*_v3.py"))


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_names_exist(path):
    source = path.read_text()
    xml = re.findall(r'sawyer_xml_path\("([^"]+)"\)', source)
    if not xml:
        pytest.skip("model chosen by a base class")
    name = xml[0] if xml[0].endswith(".xml") else f"sawyer_{xml[0]}.xml"
    model = mujoco.MjModel.from_xml_path(str(ASSETS / name))
    missing = [
        (kind, wanted)
        for kind, obj in KINDS.items()
        for wanted in re.findall(
            kind + r'_id\((?:self\._mj_model|m), "([^"]+)"\)', source
        )
        if mujoco.mj_name2id(model, obj, wanted) < 0
    ]
    assert missing == []
