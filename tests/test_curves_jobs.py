"""tools/curves_jobs.py sizes each job from the pilot's chunk records, pins
it to a clean clone and sizes stage 2's seeds from stage 1's finals.

Contract (its docstring): RAM and VRAM are the largest peak a pilot chunk
measured times --margin (VRAM with 1 GB more, for the CUDA context and
Warp), in half GB rounded up; hours are --steps at the slowest pilot rate,
a chunk after the first, times --hours-margin, rounded up; one job per side,
task and seed, ids carrying --tag; each job runs in the clone and refuses
unless it is at the commit read when the files were made, unchanged; a
clone with changes or added files is refused; stage 2 adds, per task, the
seeds with 80% power, at most --max-seeds, after those run. Expected values worked by hand below.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import tomllib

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
    head = subprocess.run(
        ["git", "-C", str(clone), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()  # fmt: skip
    argv = ["curves_jobs.py", "--pilot", *pilot, "--repo", str(clone),
            "--runs", str(tmp_path / "runs"), "--out", str(tmp_path / "jobs")]  # fmt: skip
    return tmp_path, clone, head, argv


def jobs(tmp_path):
    out = tmp_path / "jobs"
    return [tomllib.loads((out / f"{side}.jobs.toml").read_text())["jobs"]
            for side in ("metaworld", "metaworld-mjx")]  # fmt: skip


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


def test_a_job_runs_only_in_the_clone_at_its_commit_unchanged(setup, monkeypatch):
    """Catches a job that would run whatever the clone holds when it starts:
    the command must refuse once a file there is added, before running."""
    tmp_path, clone, head, argv = setup
    monkeypatch.setattr(sys, "argv", [*argv, "--tag", "t", "--tasks", "reach-v3",
                                      "--seeds", "1"])  # fmt: skip
    main()
    command = jobs(tmp_path)[0][0]["cmd"]
    assert jobs(tmp_path)[0][0]["cwd"] == str(clone)
    (clone / "added.py").write_text("")
    refused = subprocess.run(
        command, cwd=clone, capture_output=True, text=True, check=False
    )
    assert refused.returncode == 2
    log = (tmp_path / "runs" / "metaworld-reach-v3-0.log").read_text()
    assert f"not {head}" in log and "exit" not in log  # curves.py never ran


def test_a_clone_with_an_added_file_is_refused(setup, monkeypatch):
    _, clone, _, argv = setup
    (clone / "added.py").write_text("")
    monkeypatch.setattr(sys, "argv", [*argv, "--tag", "t"])
    with pytest.raises(SystemExit, match="added files"):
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
