"""tools/checkout.py: the commit a tool records is its checkout's HEAD, and a
checkout that differs from it is refused, untracked files included.

Contract: checkout.committed's docstring.
"""

import subprocess

import pytest

from checkout import committed


def git(folder, *arguments):
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", *identity, *arguments], cwd=folder, check=True)


@pytest.fixture
def checkout(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / "tool.py").write_text("x = 1\n")
    git(tmp_path, "add", "tool.py")
    git(tmp_path, "commit", "-q", "-m", "one")
    return tmp_path


def test_a_clean_checkout_records_its_head(checkout):
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=checkout,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert head.startswith(committed(checkout))


@pytest.mark.parametrize(
    ("path", "text"),
    [
        ("new_tool.py", "y = 2\n"),  # untracked: git describe --dirty misses it
        ("tool.py", "x = 2\n"),  # a tracked file edited
    ],
)
def test_a_run_from_uncommitted_code_is_refused(checkout, path, text):
    # Bug caught: rows recorded commit d5a1bf8 while the tools that wrote them
    # (train_cost.py, playground.py) were untracked files that commit lacks.
    (checkout / path).write_text(text)
    with pytest.raises(SystemExit):
        committed(checkout)

