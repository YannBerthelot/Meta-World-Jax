"""tools/curves_jobs.py sizes each job from the pilot's chunk records.

Contract (its docstring): RAM and VRAM are the largest peak a pilot chunk
measured times --margin (VRAM with 1 GB more, for the CUDA context and
Warp), in half GB rounded up; hours are --steps at the slowest pilot rate,
a chunk after the first, times --hours-margin, rounded up; one job per side,
task and seed, ids carrying --tag. Expected values worked by hand below.
"""

import json
import sys
from pathlib import Path

import tomllib

from curves_jobs import main

REPO = Path(__file__).resolve().parents[1]


def chunk(side, start, end, wall_s, rss_gb, device_gb):
    return {"side": side, "start": start, "end": end, "wall_s": wall_s,
            "rss_gb": rss_gb, "device_peak_gb": device_gb}  # fmt: skip


def test_jobs_take_the_pilots_peak_memory_and_slowest_steady_rate(
    tmp_path, monkeypatch
):
    pilot = []
    for side, device_gb in (("metaworld", 0.0), ("metaworld-mjx", 2.0)):
        path = tmp_path / f"{side}.chunks.jsonl"
        # The first chunk (compiles, waits for learning_starts) is not timed:
        # 50,000 steps in 500 s is 0.01 s a step.
        rows = [chunk(side, 0, 50_000, 5_000, 1.0, device_gb),
                chunk(side, 50_000, 100_000, 500, 1.2, device_gb)]  # fmt: skip
        path.write_text("\n".join(json.dumps(r) for r in rows))
        pilot.append(str(path))
    out = tmp_path / "jobs"
    monkeypatch.setattr(sys, "argv", [
        "curves_jobs.py", "--pilot", *pilot, "--repo", str(REPO),
        "--runs", str(tmp_path / "runs"), "--out", str(out), "--tag", "t",
        "--tasks", "reach-v3", "push-v3", "--seeds", "3",
    ])  # fmt: skip
    main()

    cpu = tomllib.loads((out / "metaworld.jobs.toml").read_text())["jobs"]
    gpu = tomllib.loads((out / "metaworld-mjx.jobs.toml").read_text())["jobs"]
    assert len(cpu) == len(gpu) == 6
    assert len({job["id"] for job in cpu + gpu}) == 12
    assert all("-t-" in job["id"] for job in cpu + gpu)
    # 1.2 GB x 1.5 = 1.8, up to 2.0; 1M steps x 0.01 s = 2.8 h, x 2 = 5.6, up to 6.
    assert {(j["ram_gb"], j["max_hours"], j["gpu"]) for j in cpu} == {(2.0, 6, "none")}
    # (2 GB + 1) x 1.5 = 4.5.
    assert {(j["vram_gb"], j["gpu"]) for j in gpu} == {(4.5, "any")}
    assert all(j["checkpoint"] and j["env"]["JAX_PLATFORMS"] == "cpu" for j in cpu)
