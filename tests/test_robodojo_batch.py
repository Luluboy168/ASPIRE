"""run-batch for robodojo: one fresh process per seed, result read from outcome.json on disk."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

from cap_harness.batch import run_seeds

# A stand-in for `cap-harness run`: writes a flat-layout run dir with an outcome.json, unless the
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


def test_robodojo_runs_each_seed_in_a_fresh_process(tmp_path: Path) -> None:
    fake = tmp_path / "fake_cli.py"
    fake.write_text(FAKE_CLI)
    program = tmp_path / "program.py"
    program.write_text("result = {}\n")
    out = tmp_path / "out"
    results = run_seeds(
        benchmark="robodojo",
        suite="insert_tubes",
        task_id=0,
        program_path=program,
        output_root=out,
        seeds=[1, 2, 13],
        workers=4,
        flat_layout=True,
        log_dir=tmp_path / "logs",
        results_jsonl=tmp_path / "results.jsonl",
        run_command=(sys.executable, str(fake)),
    )
    by_seed = {r.seed: r for r in results}
    assert by_seed[1].ok and by_seed[1].task_success is False and by_seed[1].program_ok is True
    assert by_seed[2].task_success is True
    assert not by_seed[13].ok and "exit code 139" in (by_seed[13].error or "")
    assert len({by_seed[1].worker_pid, by_seed[2].worker_pid}) == 2   # fresh process per seed
    rows = [json.loads(line) for line in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert [row["seed"] for row in rows] == [1, 2, 13]
    log = (tmp_path / "logs" / "seed_01.log").read_text()
    assert "--flat-run-dir" in log
    outcome = json.loads((Path(by_seed[1].run_dir) / "outcome.json").read_text())
    assert outcome["max_steps_seen"] == 500   # the task's own horizon, not the 1000 default


def test_unknown_benchmark_still_rejected(tmp_path: Path) -> None:
    program = tmp_path / "p.py"
    program.write_text("result = {}\n")
    with pytest.raises(ValueError):
        run_seeds(benchmark="behavior", suite="s", task_id=0, program_path=program,
                  output_root=tmp_path, seeds=[1])
