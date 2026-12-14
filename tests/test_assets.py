"""The model files are Meta-World 3.0.0's, byte for byte."""

import hashlib
from pathlib import Path

import metaworld

import metaworld_mjx

OURS = Path(metaworld_mjx.__file__).parent / "assets"
THEIRS = Path(metaworld.__file__).parent / "assets"


def digests(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_assets_are_metaworlds_byte_for_byte():
    ours, theirs = digests(OURS), digests(THEIRS)
    assert sorted(ours) == sorted(theirs)
    differing = [name for name in ours if ours[name] != theirs[name]]
    assert differing == []


def test_metaworld_is_the_pinned_release():
    from importlib.metadata import version

    assert version("metaworld") == "3.0.0"
