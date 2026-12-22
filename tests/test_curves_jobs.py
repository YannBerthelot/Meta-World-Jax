"""tools/curves_jobs.py sizes each job from the pilot's chunk records, pins
it to a clean clone and sizes stage 2's seeds from stage 1's finals.

Contract (its docstring): RAM and VRAM are the largest peak a pilot chunk
measured times --margin (VRAM with 1 GB more, for the CUDA context and
Warp), in half GB rounded up; hours are --steps at the slowest pilot rate,
a chunk after the first, times --hours-margin, rounded up; one job per side,
task and seed, ids carrying --tag; each job runs in --runs and refuses
unless the clone (git -C) is at the commit read when the files were made,
unchanged; a
clone with changes or added files is refused; stage 2 adds, per task, the
seeds with 80% power, at most --max-seeds, after those run. Expected values worked by hand below.
"""

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import plot_curves
from curves_jobs import main

REPO = Path(__file__).resolve().parents[1]


def chunk(side, start, end, wall_s, rss_gb, device_gb):
    return {"side": side, "start": start, "end": end, "wall_s": wall_s,
            "rss_gb": rss_gb, "device_peak_gb": device_gb}  # fmt: skip


@pytest.fixture
def setup(tmp_path):
    pilot = []
    for side, device_gb in (("metaworld", 0.0), ("metaworld-mjx", 2.0)):
        path = tmp_path / f"{side}.chunks.jsonl"
        # The first chunk (compiles, waits for learning_starts) is not timed:
        # 50,000 steps in 500 s is 0.01 s a step.
        rows = [chunk(side, 0, 50_000, 5_000, 1.0, device_gb),
                chunk(side, 50_000, 100_000, 500, 1.2, device_gb)]  # fmt: skip
        path.write_text("\n".join(json.dumps(r) for r in rows))
        pilot.append(str(path))
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", str(REPO), str(clone)], check=True)
    # An empty commit of the clone's own, so that "one commit short of HEAD"
    # exists in a shallow checkout too (CI's is one commit deep).
    subprocess.run(
        ["git", "-C", str(clone), "-c", "user.name=test", "-c", "user.email=test@example.invalid",
         "commit", "-q", "--allow-empty", "-m", "test head"],
        check=True,
    )  # fmt: skip
    head = subprocess.run(
        ["git", "-C", str(clone), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()  # fmt: skip
    # The branch the jobs check, held by the clone itself, so that the tests do
    # not depend on the branches of the checkout they run in.
    # "older" stops one commit short of HEAD: a branch HEAD is not on.
    for command in (["branch", "-f", "reviewed", head], ["branch", "-f", "older", head + "~1"],
                    ["remote", "add", "self", str(clone)],
                    ["fetch", "-q", "self"]):  # fmt: skip
        subprocess.run(["git", "-C", str(clone), *command], check=True)
    argv = ["curves_jobs.py", "--pilot", *pilot, "--repo", str(clone),
            "--commit", head, "--branch", "self/reviewed",
            "--runs", str(tmp_path / "runs"), "--out", str(tmp_path / "jobs")]  # fmt: skip
    return tmp_path, clone, head, argv


def jobs(tmp_path):
    out = tmp_path / "jobs"
    return [tomllib.loads((out / f"{side}.jobs.toml").read_text())["jobs"]
            for side in ("metaworld", "metaworld-mjx")]  # fmt: skip


def test_every_job_names_the_session_labd_reports_to(setup, monkeypatch):
    """Catches jobs whose failures and timeouts labd can tell no session of."""
    tmp_path, _, _, argv = setup
    monkeypatch.setattr(sys, "argv", [*argv, "--tag", "t", "--tasks", "reach-v3",
                                      "--seeds", "2", "--session", "local_x"])  # fmt: skip
    main()

    cpu, gpu = jobs(tmp_path)
    assert {job["session"] for job in cpu + gpu} == {"local_x"}


def test_jobs_take_the_pilots_peak_memory_and_slowest_steady_rate(setup, monkeypatch):
    tmp_path, _, _, argv = setup
    monkeypatch.setattr(sys, "argv", [*argv, "--tag", "t", "--tasks", "reach-v3",
                                      "push-v3", "--seeds", "3"])  # fmt: skip
    main()

    cpu, gpu = jobs(tmp_path)
    assert len(cpu) == len(gpu) == 6
    assert len({job["id"] for job in cpu + gpu}) == 12
    assert all("-t-" in job["id"] for job in cpu + gpu)
    # 1.2 GB x 1.5 = 1.8, up to 2.0; 1M steps x 0.01 s = 2.8 h, x 2 = 5.6, up to 6.
    assert {(j["ram_gb"], j["max_hours"], j["gpu"]) for j in cpu} == {(2.0, 6, "none")}
    # (2 GB + 1) x 1.5 = 4.5.
    assert {(j["vram_gb"], j["gpu"]) for j in gpu} == {(4.5, "any")}
    assert all(j["checkpoint"] and j["env"]["JAX_PLATFORMS"] == "cpu" for j in cpu)


def test_a_job_runs_only_while_the_clone_is_at_its_commit(setup, monkeypatch):
    """Catches a job that would run whatever the clone holds when it starts,
    or that checks its working directory instead of the clone: the command,
    run in --runs, must refuse once a file is added to the clone."""
    tmp_path, clone, head, argv = setup
    monkeypatch.setattr(sys, "argv", [*argv, "--tag", "t", "--tasks", "reach-v3",
                                      "--seeds", "1"])  # fmt: skip
    main()
    job, log = jobs(tmp_path)[0][0], tmp_path / "runs" / "metaworld-reach-v3-0.log"
    assert job["cwd"] == str(tmp_path / "runs")
    # The clean clone passes: the command goes on to the clone's venv, which
    # this one lacks (exit 127).
    subprocess.run(job["cmd"], cwd=job["cwd"], check=False)
    assert "exit 127" in log.read_text() and "not" not in log.read_text()
    log.unlink()
    (clone / "MUJOCO_LOG.TXT").write_text("a warning")  # git-ignored: no refusal
    subprocess.run(job["cmd"], cwd=job["cwd"], check=False)
    assert "exit 127" in log.read_text()
    log.unlink()
    (clone / "added.py").write_text("")
    refused = subprocess.run(job["cmd"], cwd=job["cwd"], check=False)
    assert refused.returncode == 2
    assert f"not {head}" in log.read_text() and "exit" not in log.read_text()


def test_a_clone_with_an_added_file_is_refused(setup, monkeypatch):
    _, clone, _, argv = setup
    (clone / "added.py").write_text("")
    monkeypatch.setattr(sys, "argv", [*argv, "--tag", "t"])
    with pytest.raises(SystemExit, match="added files"):
        main()


def test_a_commit_not_on_the_branch_or_not_the_clones_is_refused(setup, monkeypatch):
    """Catches jobs pinned to unreviewed code, or to a commit the clone is not at."""
    _, _, head, argv = setup
    off_branch = [*argv, "--tag", "t", "--branch", "self/older"]
    monkeypatch.setattr(sys, "argv", off_branch)
    with pytest.raises(SystemExit, match="not on self/older"):
        main()
    other = [a if a != head else "0" * 40 for a in argv]
    monkeypatch.setattr(sys, "argv", [*other, "--tag", "t"])
    with pytest.raises(SystemExit, match="not 0000"):
        main()


def finals_rows(task, side, finals):
    return [{"task": task, "side": side, "seed": seed, "returns": [x] * 10}
            for seed, x in enumerate(finals)]  # fmt: skip


def test_stage_two_adds_the_seeds_80_percent_power_asks_for_up_to_the_cap(
    setup, monkeypatch
):
    tmp_path, _, _, argv = setup
    monkeypatch.setattr(plot_curves, "EXPERIMENTS", 200)
    rows = (
        # sd 16.3 a side over an IQM of 100: cv 0.163, about 260 seeds for
        # 80% by normal theory, capped at 30: 26 more.
        finals_rows("reach-v3", "metaworld", [80, 100, 100, 120])
        + finals_rows("reach-v3", "metaworld-mjx", [90, 110, 110, 130])
        # cv 0.016: 3 seeds give 80% by normal theory, the 4 run stay.
        + finals_rows("push-v3", "metaworld", [98, 100, 100, 102])
        + finals_rows("push-v3", "metaworld-mjx", [98, 100, 100, 102])
    )
    stage_one = tmp_path / "stage1.jsonl"
    stage_one.write_text("\n".join(json.dumps(r) for r in rows))
    monkeypatch.setattr(sys, "argv", [*argv, "--tag", "u", "--tasks", "reach-v3",
                                      "push-v3", "--size-from", str(stage_one),
                                      "--max-seeds", "30"])  # fmt: skip
    main()
    for side in jobs(tmp_path):
        assert sorted(int(j["id"][-2:]) for j in side) == list(range(4, 30))
        assert all("reach-v3" in j["id"] for j in side)


def test_packed_gpu_jobs_name_their_seed_range_and_size_for_all_their_seeds(
    setup, monkeypatch
):
    """Catches a packed job sized for one seed (it would be killed at its
    memory or hour cap), the CPU side packed (Python-stepped envs refuse the
    seed hook), or two jobs sharing an id (labd never reuses one)."""
    tmp_path, _, _, argv = setup
    monkeypatch.setattr(sys, "argv", [*argv, "--tag", "t", "--tasks", "reach-v3",
                                      "--seeds", "5", "--seeds-per-job", "5"])  # fmt: skip
    main()

    cpu, gpu = jobs(tmp_path)
    assert len(cpu) == 5 and len(gpu) == 1
    assert gpu[0]["id"].endswith("metaworld-mjx-reach-v3-s00-04")
    # Per seed 2 GB x 5 = 10, (10 + 1) x 1.5 = 16.5; 5 seeds x 1M x 0.01 s =
    # 13.9 h, x 2 = 27.8, up to 28.
    assert (gpu[0]["vram_gb"], gpu[0]["max_hours"]) == (16.5, 28)
    assert "--seed 0 1 2 3 4" in gpu[0]["cmd"][-1]
