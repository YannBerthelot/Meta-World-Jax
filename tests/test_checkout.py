"""tools/checkout.py: the commit a tool records is its checkout's HEAD, and a
checkout that differs from it is refused, untracked files included; the
tools' default outputs at the root (.gitignore) are not a difference.

Contract: checkout.committed's docstring and the repository's .gitignore.
"""

import pathlib
import shutil
import subprocess

import pytest

from checkout import committed

REPOSITORY = pathlib.Path(__file__).resolve().parents[1]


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


@pytest.mark.parametrize(
    "path", ["speed.jsonl", "train_cost.jsonl", "train_cost.jsonl.ckpt/1.pkl"]
)
def test_a_runs_own_output_at_the_root_does_not_refuse_it(checkout, path):
    # Bug caught: speed.py's second side, or any --resume, refused because the
    # run's default --out (or train_cost's OUT.ckpt/) was an untracked file.
    shutil.copy(REPOSITORY / ".gitignore", checkout / ".gitignore")
    git(checkout, "add", ".gitignore")
    git(checkout, "commit", "-q", "-m", "ignore")
    (checkout / path).parent.mkdir(parents=True, exist_ok=True)
    (checkout / path).write_text("{}\n")
    committed(checkout)


def test_a_new_result_kept_in_docs_data_still_refuses(checkout):
    # Bug caught: a root-blind ignore rule (*.jsonl) hiding docs/data's result
    # files, so a run from a checkout missing one recorded a clean commit.
    shutil.copy(REPOSITORY / ".gitignore", checkout / ".gitignore")
    git(checkout, "add", ".gitignore")
    git(checkout, "commit", "-q", "-m", "ignore")
    (checkout / "docs" / "data").mkdir(parents=True)
    (checkout / "docs" / "data" / "new.jsonl").write_text("{}\n")
    with pytest.raises(SystemExit):
        committed(checkout)
