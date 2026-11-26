"""run-batch for robodojo: persistent workers per seed folder, fresh-process fallback."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

from cap_harness.batch import run_seeds

# Stand-in for `cap-harness run`: writes a flat-layout run dir with an outcome.json, unless the
# seed is 13, where it dies without one (like an Isaac crash during load).
FAKE_CLI = r"""
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
assert args[0] == "run"
get = lambda flag: args[args.index(flag) + 1]
seed = int(get("--seed"))
if seed == 13:
    sys.exit(139)
root = Path(get("--output-root")) / f"{seed:04d}" / f"run-{os.getpid()}"
root.mkdir(parents=True)
(root / "outcome.json").write_text(json.dumps({
    "program_ok": True, "task_success": seed == 2, "termination_reason": "program_completed",
    "max_steps_seen": int(get("--max-steps")),
}))
print("argv", json.dumps(args))
"""

# Stand-in for a persistent worker: one process serves its whole queue; seed 7 kills it.
FAKE_WORKER = r"""
import json, os, sys
jobs_path, results_path = sys.argv[1:3]
jobs = json.load(open(jobs_path))
with open(results_path, "a") as out:
    for index, job in enumerate(jobs):
        if job["seed"] == 7:
            os._exit(3)
        out.write(json.dumps({
            "seed": job["seed"], "ok": True, "run_dir": f"/fake/{job['seed']}",
            "program_ok": True, "task_success": False, "termination_reason": "program_completed",
            "wall_s": 1.0, "worker_pid": os.getpid(), "worker_seed_index": index,
            "max_rss_mb": 0.0, "error": None,
        }) + "\n")
        out.flush()
os._exit(0)
"""


def _program(tmp_path: Path) -> Path:
    program = tmp_path / "program.py"
    program.write_text("result = {}\n")
    return program


def test_fresh_mode_runs_each_seed_in_its_own_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CAP_HARNESS_ROBODOJO_BATCH", "fresh")
    fake = tmp_path / "fake_cli.py"
    fake.write_text(FAKE_CLI)
    results = run_seeds(
        benchmark="robodojo",
        suite="insert_tubes",
        task_id=0,
        program_path=_program(tmp_path),
        output_root=tmp_path / "out",
        seeds=[1, 2, 13],
        flat_layout=True,
        log_dir=tmp_path / "logs",
        results_jsonl=tmp_path / "results.jsonl",
        run_command=(sys.executable, str(fake)),
    )
    by_seed = {r.seed: r for r in results}
    assert by_seed[1].ok and by_seed[1].task_success is False and by_seed[1].program_ok is True
    assert by_seed[2].task_success is True
    assert not by_seed[13].ok and "exit code 139" in (by_seed[13].error or "")
    assert by_seed[1].worker_pid != by_seed[2].worker_pid
    assert "--flat-run-dir" in (tmp_path / "logs" / "seed_01.log").read_text()
    outcome = json.loads((Path(by_seed[1].run_dir) / "outcome.json").read_text())
    assert outcome["max_steps_seen"] == 500   # the task's own horizon, not the 1000 default


def test_persistent_workers_share_a_process_per_queue_and_split_by_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cap_harness.batch as batch

    assert batch.ROBODOJO_MAX_WORKERS == 1          # the 24 GB default
    monkeypatch.setattr(batch, "ROBODOJO_MAX_WORKERS", 2)   # exercise the split itself
    monkeypatch.delenv("CAP_HARNESS_ROBODOJO_BATCH", raising=False)
    worker = tmp_path / "fake_worker.py"
    worker.write_text(FAKE_WORKER)
    fake_cli = tmp_path / "fake_cli.py"
    fake_cli.write_text(FAKE_CLI)
    results = run_seeds(
        benchmark="robodojo",
        suite="insert_tubes",
        task_id=0,
        program_path=_program(tmp_path),
        output_root=tmp_path / "out",
        seeds=[1, 2, 101, 102, 103, 104],
        workers=5,                                   # capped at ROBODOJO_MAX_WORKERS
        flat_layout=True,
        log_dir=tmp_path / "logs",
        results_jsonl=tmp_path / "results.jsonl",
        run_command=(sys.executable, str(fake_cli)),
        worker_command=(sys.executable, str(worker)),
    )
    by_seed = {r.seed: r for r in results}
    assert sorted(by_seed) == [1, 2, 101, 102, 103, 104]
    assert all(r.ok for r in results)
    # Folder 1 (seeds 101-104) is split round-robin over two workers: 101,103 | 102,104.
    assert by_seed[101].worker_pid == by_seed[103].worker_pid
    assert by_seed[102].worker_pid == by_seed[104].worker_pid
    assert by_seed[101].worker_pid != by_seed[102].worker_pid
    assert by_seed[103].worker_seed_index == 1
    # Folder 0 gets its own workers: no process serves two folders.
    folder0 = {by_seed[1].worker_pid, by_seed[2].worker_pid}
    folder1 = {by_seed[101].worker_pid, by_seed[102].worker_pid}
    assert not folder0 & folder1


def test_seeds_lost_with_a_dead_worker_are_rerun_fresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CAP_HARNESS_ROBODOJO_BATCH", raising=False)
    worker = tmp_path / "fake_worker.py"
    worker.write_text(FAKE_WORKER)
    fake_cli = tmp_path / "fake_cli.py"
    fake_cli.write_text(FAKE_CLI)
    results = run_seeds(
        benchmark="robodojo",
        suite="insert_tubes",
        task_id=0,
        program_path=_program(tmp_path),
        output_root=tmp_path / "out",
        seeds=[6, 7, 8],
        workers=1,
        flat_layout=True,
        log_dir=tmp_path / "logs",
        run_command=(sys.executable, str(fake_cli)),
        worker_command=(sys.executable, str(worker)),
    )
    by_seed = {r.seed: r for r in results}
    assert by_seed[6].run_dir == "/fake/6"               # from the worker
    assert by_seed[7].ok and by_seed[8].ok               # worker died at 7: both re-run fresh
    assert Path(by_seed[7].run_dir).parent.name == "0007"


def test_unknown_benchmark_still_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        run_seeds(benchmark="behavior", suite="s", task_id=0, program_path=_program(tmp_path),
                  output_root=tmp_path, seeds=[1])


FAKE_GPU_WORKER = r"""
import json, os, sys
jobs_path, results_path = sys.argv[1:3]
gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "unset")
with open(results_path, "a") as out:
    for index, job in enumerate(json.load(open(jobs_path))):
        out.write(json.dumps({
            "seed": job["seed"], "ok": True, "run_dir": f"/fake/{job['seed']}/gpu{gpu}",
            "program_ok": True, "task_success": False, "termination_reason": "program_completed",
            "wall_s": 1.0, "worker_pid": os.getpid(), "worker_seed_index": index,
            "max_rss_mb": 0.0, "error": None,
        }) + "\n")
os._exit(0)
"""


def test_listed_gpus_get_one_worker_each(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CAP_HARNESS_ROBODOJO_BATCH", raising=False)
    monkeypatch.setenv("CAP_HARNESS_ROBODOJO_GPUS", "0, 1")
    worker = tmp_path / "gpu_worker.py"
    worker.write_text(FAKE_GPU_WORKER)
    results = run_seeds(
        benchmark="robodojo",
        suite="insert_tubes",
        task_id=0,
        program_path=_program(tmp_path),
        output_root=tmp_path / "out",
        seeds=[101, 102, 103, 104, 105],
        workers=8,                                     # capped at the two listed GPUs
        flat_layout=True,
        log_dir=tmp_path / "logs",
        worker_command=(sys.executable, str(worker)),
    )
    gpu_of = {r.seed: r.run_dir.rsplit("gpu", 1)[1] for r in results}
    assert gpu_of == {101: "0", 102: "1", 103: "0", 104: "1", 105: "0"}
    assert len({r.worker_pid for r in results}) == 2
