"""Held-out validation re-runs, once, a seed cut short by an unreachable provider service.

Also covers the RoboDojo run-batch pre-sweep SAM3 health check.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / ".claude" / "skills" / "iterative-debugging" / "scripts"


def load_validation():
    spec = importlib.util.spec_from_file_location("run_validation", SCRIPTS / "run_validation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _argv(program: Path, output_root: Path, extra: list[str]) -> list[str]:
    return [
        "run_validation.py",
        "--suite", "libero_goal_swap", "--task-id", "0", "--gpu", "3",
        "--program", str(program), "--output-root", str(output_root),
        "--seeds", "1", "2", "3", "--init-mode", "seeded", *extra,
    ]


def _passthrough(command):
    if not command or Path(str(command[0])).name not in {"cap-harness", "cap-harness.exe"}:
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    return None


def _finished_run(results_base: Path, seed: int, attempt: int, *, unavailable: bool) -> Path:
    run_dir = results_base / f"{seed:04d}" / f"run-{seed}-{attempt}"
    (run_dir / "source").mkdir(parents=True, exist_ok=True)
    (run_dir / "outcome.json").write_text(json.dumps({
        "program_ok": not unavailable,
        "task_success": not unavailable,
        "termination_reason": "program_error" if unavailable else "task_succeeded",
        "steps_executed": 0 if unavailable else 120,
    }))
    calls = [{"tool": "get_robot_state", "ok": True, "failure_code": None}]
    if unavailable:
        calls.append({"tool": "segment_text", "ok": False, "failure_code": "provider_unavailable"})
    (run_dir / "source" / "program-result.json").write_text(
        json.dumps({"$type": "ProgramExecutionResult", "ok": not unavailable, "calls": calls})
    )
    return run_dir


@pytest.mark.parametrize("workers", [1, 2])
def test_provider_unavailable_seed_is_rerun_once_and_both_attempts_kept(
    tmp_path, monkeypatch, capsys, workers
):
    validation = load_validation()
    program = tmp_path / "fix_code.py"
    program.write_text("result = {}\n")
    output_root = tmp_path / "validation"
    attempts: dict[int, int] = {}
    commands: list[list[str]] = []

    def run_one(results_base: Path, seed: int) -> Path:
        attempts[seed] = attempts.get(seed, 0) + 1
        # Seed 2's first attempt hits a busy SAM3; seed 3 keeps failing (rerun only once).
        unavailable = (seed == 2 and attempts[seed] == 1) or seed == 3
        return _finished_run(results_base, seed, attempts[seed], unavailable=unavailable)

    def fake_run(command, **kwargs):
        passthrough = _passthrough(command)
        if passthrough is not None:
            return passthrough
        commands.append(command)
        results_base = Path(command[command.index("--output-root") + 1])
        if command[1] == "run-batch":
            results_jsonl = Path(command[command.index("--results-jsonl") + 1])
            seeds = [int(v) for v in command[command.index("--seeds") + 1 : command.index("--program")]]
            with results_jsonl.open("a") as stream:
                for seed in seeds:
                    run_dir = run_one(results_base, seed)
                    stream.write(json.dumps({"seed": seed, "ok": True, "run_dir": str(run_dir)}) + "\n")
        else:
            seed = int(command[command.index("--seed") + 1])
            kwargs["stdout"].write(f"run: {run_one(results_base, seed)}\n")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(validation.subprocess, "run", fake_run)
    extra = ["--workers", str(workers)] if workers > 1 else []
    monkeypatch.setattr(validation.sys, "argv", _argv(program, output_root, extra))
    validation.main()

    assert attempts == {1: 1, 2: 2, 3: 2}
    manifest_path = next(output_root.rglob("manifest.json"))
    manifest = json.loads(manifest_path.read_text())
    assert manifest["status"] == "complete" and manifest["trials"] == 3
    row = manifest["results"]["2"]
    assert row["task_success"] is True                       # the second attempt is scored
    assert row["run_dir"].endswith("run-2-2")
    assert row["infra_rerun"]["reason"] == "provider_unavailable"
    assert row["infra_rerun"]["first_attempt"]["run_dir"].endswith("run-2-1")
    assert Path(row["infra_rerun"]["first_attempt"]["run_dir"]).is_dir()   # kept on disk
    assert manifest["results"]["3"]["infra_rerun"]["reason"] == "provider_unavailable"
    assert manifest["results"]["3"]["task_success"] is False
    assert "infra_rerun" not in manifest["results"]["1"]
    assert [entry["seed"] for entry in manifest["infra_reruns"]] == [2, 3]
    assert manifest["passes"] == 2
    out = capsys.readouterr().out
    assert "seed 02: infrastructure rerun: provider_unavailable" in out
    assert "score" not in out.lower()
    run_dir = manifest_path.parent
    if workers > 1:
        assert len(commands) == 2
        assert commands[1][commands[1].index("--seeds") + 1 : commands[1].index("--program")] == ["2", "3"]
        assert (run_dir / "batch-results.jsonl").is_file()
        assert (run_dir / "batch-results.infra_rerun.jsonl").is_file()
        assert commands[1][commands[1].index("--log-dir") + 1] == str(run_dir / "logs" / "infra_rerun")
    else:
        assert len(commands) == 5
        assert (run_dir / "logs" / "seed_02.log").is_file()
        assert (run_dir / "logs" / "infra_rerun" / "seed_02.log").is_file()


def test_no_infra_rerun_flag_disables_it(tmp_path, monkeypatch):
    validation = load_validation()
    program = tmp_path / "fix_code.py"
    program.write_text("result = {}\n")
    output_root = tmp_path / "validation"
    runs: list[int] = []

    def fake_run(command, **kwargs):
        passthrough = _passthrough(command)
        if passthrough is not None:
            return passthrough
        seed = int(command[command.index("--seed") + 1])
        runs.append(seed)
        results_base = Path(command[command.index("--output-root") + 1])
        kwargs["stdout"].write(f"run: {_finished_run(results_base, seed, 1, unavailable=True)}\n")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(validation.subprocess, "run", fake_run)
    monkeypatch.setattr(validation.sys, "argv", _argv(program, output_root, ["--no-infra-rerun"]))
    validation.main()
    assert runs == [1, 2, 3]


def test_infra_failure_code_reads_call_traces(tmp_path):
    validation = load_validation()
    assert validation.infra_failure_code(None) is None
    assert validation.infra_failure_code(tmp_path / "missing") is None
    ok = _finished_run(tmp_path, 1, 1, unavailable=False)
    bad = _finished_run(tmp_path, 2, 1, unavailable=True)
    assert validation.infra_failure_code(ok) is None
    assert validation.infra_failure_code(bad) == "provider_unavailable"


# ---------------------------------------------------------------- SAM3 pre-sweep health check
def test_wait_for_sam3_retries_then_proceeds(capsys):
    from cap_harness.batch import wait_for_sam3

    now = [0.0]
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    answers = iter([False, RuntimeError("refused"), True])

    def probe() -> bool:
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    assert wait_for_sam3(probe, wait_s=120, interval_s=10, sleep=sleep, clock=lambda: now[0])
    assert sleeps == [10, 10]
    assert "ready after 3 probe(s)" in capsys.readouterr().out

    now[0] = 0.0
    sleeps.clear()
    assert not wait_for_sam3(lambda: False, wait_s=25, interval_s=10, sleep=sleep, clock=lambda: now[0])
    assert sleeps == [10, 10, 5]
    assert "starting the sweep anyway" in capsys.readouterr().out


def test_robodojo_batch_runs_the_health_check_only_for_real_runs(tmp_path, monkeypatch):
    from cap_harness import batch

    calls: list[int] = []
    monkeypatch.setattr(batch, "wait_for_sam3", lambda *a, **k: calls.append(1) or True)
    monkeypatch.setattr(batch, "_run_robodojo_persistent", lambda *a, **k: None)
    program = tmp_path / "p.py"
    program.write_text("result = {}\n")
    common = {
        "benchmark": "robodojo", "suite": "insert_tubes", "task_id": 0,
        "program_path": program, "output_root": tmp_path / "out", "seeds": [1],
        "max_steps": 10, "log_dir": tmp_path / "logs",
    }
    monkeypatch.delenv("CAP_HARNESS_ROBODOJO_BATCH", raising=False)
    monkeypatch.delenv(batch.SAM3_HEALTHCHECK_VAR, raising=False)
    batch.run_seeds(**common)
    assert calls == [1]
    batch.run_seeds(**common, worker_command=("python",))        # substituted workers: skipped
    assert calls == [1]
    monkeypatch.setenv(batch.SAM3_HEALTHCHECK_VAR, "0")
    batch.run_seeds(**common)
    assert calls == [1]
