"""Bring up RoboDojo's own evaluation environment inside the harness process.

This mirrors ``RoboDojo/src/eval_client/main.py`` step for step (same YAML files, same
``process_randomization``/``process_config`` calls, same task class wrapped by
``create_eval_env``) so scenes, physics, controller and success checks are exactly the ones the
official evaluation uses. Two things differ:

* the WebSocket policy client is replaced by an inert stub, because the harness drives the
  environment itself instead of serving actions to it;
* depth (``distance_to_image_plane``) is enabled on every camera, because the harness projects
  segmentation masks into 3D.

Isaac Sim must be launched before any ``env.*`` module is imported, so everything here is lazy.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Any

from cap_harness.robodojo.registry import robodojo_root

_SIMULATION_APP: Any | None = None
#: Set to "1" by a run-batch worker that serves several seeds of one seed folder in one process.
PERSISTENT_ENV_VAR = "CAP_HARNESS_ROBODOJO_PERSISTENT"
_PERSISTENT_ENVIRONMENTS: dict[tuple[str, int], Any] = {}
MULTI_GPU_OFF = "--/renderer/multiGpu/enabled=false"
DEPTH_ANNOTATOR = {"type": "distance_to_image_plane", "device": "cpu"}
STUB_POLICY_NAME = "aspire"


class _InertModelClient:
    """Stands in for XPolicyLab's ``WsModelClient``; the harness is the policy."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def call(self, *args: object, **kwargs: object) -> None:
        return None

    def close(self) -> None:
        return None


def _ensure_import_paths(root: Path) -> None:
    # RoboDojo's top-level packages (env, task, utils, src) must win; XPolicyLab also ships a
    # ``utils`` package, so it goes last and only serves ``client_server``.
    text = os.fspath(root)
    if text in sys.path:
        sys.path.remove(text)
    sys.path.insert(0, text)
    xpolicy = os.fspath(root / "XPolicyLab")
    if xpolicy not in sys.path:
        sys.path.append(xpolicy)


def launch_app(*, gpu_id: int | None = None) -> Any:
    """Start Isaac Sim once per process with the flags ``scripts/eval_policy.sh`` uses."""
    global _SIMULATION_APP
    if _SIMULATION_APP is not None:
        return _SIMULATION_APP
    root = robodojo_root()
    if not (root / "env" / "global_configs.py").is_file():
        raise FileNotFoundError(f"ROBODOJO_ROOT does not look like a RoboDojo checkout: {root}")
    _ensure_import_paths(root)
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(add_help=False)
    AppLauncher.add_app_launcher_args(parser)
    argv = ["--headless", "--enable_cameras"]
    if gpu_id is not None:
        argv += ["--device", f"cuda:{gpu_id}"]
    args = parser.parse_args(argv)

    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

    add_zero_delay_kit_args(args)
    # One simulator renders on one GPU. With several GPUs present, Kit's multi-GPU renderer
    # crashed in librtx.scenedb at the first rendered frame (Isaac Sim 5.1, driver 610).
    args.kit_args = ((getattr(args, "kit_args", None) or "") + " " + MULTI_GPU_OFF).strip()
    saved_argv = list(sys.argv)
    sys.argv = saved_argv[:1]  # Kit parses sys.argv and rejects unknown flags.
    try:
        _SIMULATION_APP = AppLauncher(args).app
    finally:
        sys.argv = saved_argv
    return _SIMULATION_APP


def _enable_depth(camera_cfg: Any) -> None:
    from omegaconf import OmegaConf

    annotators = camera_cfg.get("annotator")
    if annotators is None:
        return
    for name in list(annotators.keys()):
        entry = annotators[name]
        if entry is None or not entry.get("enabled", True):
            continue
        OmegaConf.update(
            camera_cfg,
            f"annotator.{name}.depth_capture",
            dict(DEPTH_ANNOTATOR),
            force_add=True,
        )


def build_env_config(task_name: str, eval_seed: int, *, device_id: int = 0) -> tuple[Any, int]:
    """The env config ``main.py`` would build for ``--num_envs 1``, plus depth."""
    root = robodojo_root()
    _ensure_import_paths(root)
    import importlib

    from env.global_configs import BENCHMARK, ENV_CONFIG_PATH, ROOT_DIR
    from omegaconf import OmegaConf
    from utils.load_file import load_yaml
    from utils.pipeline_utils import (
        process_config,
        process_randomization,
        resolve_random_task_num_envs,
    )

    from cap_harness.robodojo.registry import ROBODOJO_ENV_CONFIG

    task_registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")
    benchmark_path = os.path.join(ROOT_DIR, "task", BENCHMARK)
    eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, ROBODOJO_ENV_CONFIG + ".yml"))
    eval_cfg["task_name"] = task_name
    eval_cfg["num_envs"] = 1
    eval_cfg["device_id"] = device_id
    eval_cfg["eval_batch"] = False
    eval_cfg["policy_name"] = STUB_POLICY_NAME
    eval_cfg["additional_info"] = "aspire"
    eval_cfg["seed"] = int(eval_seed)
    eval_cfg["physx_monitor_enabled"] = False
    observation = eval_cfg.setdefault("observation", {})
    vision = observation.setdefault("vision", {})
    vision["depth"] = True
    # Intrinsics and camera poses are read by the adapter directly from the camera manager.
    vision["intrinsic_matrix"] = False
    vision["extrinsic_matrix"] = False

    deploy_cfg = {
        "policy_name": STUB_POLICY_NAME,
        "port": 0,
        "host": "localhost",
        "protocol": "ws",
        "policy_server_url": "ws://localhost:0",
        "evaluation_id": "aspire",
        "trial_id": f"{task_name}-aspire",
        "action_case_id": f"{task_name}_case",
        "repeat_index": None,
    }

    def section(kind: str, name: str) -> Any:
        return load_yaml(os.path.join(ENV_CONFIG_PATH, kind, name + ".yml"))

    env_cfg = OmegaConf.create(
        {
            "sim": section("sim", eval_cfg["config"]["sim"]),
            "scene": section("scene", eval_cfg["config"]["scene"]),
            "camera": section("camera", eval_cfg["config"]["camera"]),
            "robot": section("robot", eval_cfg["config"]["robot"]),
            "task_env": load_yaml(
                task_registry.task_config_path(os.path.join(benchmark_path, "config"), task_name)
            ),
            "eval_cfg": eval_cfg,
            "deploy_cfg": deploy_cfg,
        }
    )
    num_envs = resolve_random_task_num_envs(task_name, 1, env_cfg.sim)
    if num_envs != 1:
        raise RuntimeError(f"RoboDojo resolved num_envs={num_envs}; the harness needs exactly 1")
    OmegaConf.update(env_cfg, "sim.scene.num_envs", 1, force_add=True)
    OmegaConf.update(env_cfg, "eval_cfg.num_envs", 1, force_add=True)
    env_cfg = process_randomization(env_cfg)
    env_cfg, eval_num = process_config(env_cfg, task_name=task_name)
    # process_config may swap the camera file, so depth is enabled afterwards.
    _enable_depth(env_cfg.camera)
    OmegaConf.update(
        env_cfg,
        "camera.default_frequency",
        eval_cfg["observation"].get("collect_freq", 0),
        force_add=True,
    )
    env_cfg.sim.seed = [0]
    return env_cfg, int(eval_num)


def persistent() -> bool:
    """Whether this process keeps Isaac and the environment alive between episodes.

    RoboDojo's own evaluation (``src/eval_client/main.py``) builds one environment per task and
    seed folder and calls ``env.reset`` for each layout in turn; a persistent worker does the
    same instead of paying Isaac start-up and scene loading for every seed.
    """
    return os.environ.get(PERSISTENT_ENV_VAR) == "1"


def create_environment(task_name: str, eval_seed: int, *, gpu_id: int | None = None) -> Any:
    """Construct RoboDojo's ``EvalEnv`` for one task and evaluation-seed folder.

    In a persistent worker the environment is built once and returned again for later seeds of
    the same task and folder; a different task or folder in the same process is refused.
    """
    key = (task_name, int(eval_seed))
    if persistent():
        if key in _PERSISTENT_ENVIRONMENTS:
            return _PERSISTENT_ENVIRONMENTS[key]
        if _PERSISTENT_ENVIRONMENTS:
            raise RuntimeError(
                f"persistent RoboDojo worker already holds {next(iter(_PERSISTENT_ENVIRONMENTS))}; "
                f"{key} needs its own worker"
            )
    app = launch_app(gpu_id=gpu_id)
    env_cfg, _ = build_env_config(task_name, eval_seed, device_id=gpu_id or 0)
    import src.eval_client.eval_env as eval_env_module

    eval_env_module.WsModelClient = _InertModelClient
    env = eval_env_module.create_eval_env(env_cfg, app, resume_state=None)
    if persistent():
        _PERSISTENT_ENVIRONMENTS[key] = env
    return env


def close_app() -> None:
    global _SIMULATION_APP
    app, _SIMULATION_APP = _SIMULATION_APP, None
    if app is not None:
        try:
            app.close()
        except Exception:
            pass


__all__ = [
    "PERSISTENT_ENV_VAR",
    "build_env_config",
    "close_app",
    "create_environment",
    "launch_app",
    "persistent",
]
