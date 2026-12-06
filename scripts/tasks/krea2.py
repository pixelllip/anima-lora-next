"""``tasks.py lora`` -> Krea-2 training, with upstream's exact command shape.

``anima-lora-next`` keeps two training lines. The Anima/MOSS ones stay on upstream's
trainer; Krea-2 goes through the vendored chain in ``library/krea2_train/`` (copied
verbatim from ``krea2-webui``). Both are reached the same way upstream reaches them::

    python tasks.py lora METHOD=krea2_lora_4060_8gb PRESET=low_vram_blockswap
    python tasks.py lora METHOD=krea2_lora PRESET=default --max_train_steps 20

``scripts/tasks/training.py::cmd_lora`` routes here when ``METHOD`` names a Krea-2
method file (``model_family = "krea2_raw"``) inside the vendored config snapshot.

``--method``/``--preset``/``--methods_subdir`` assembly mirrors
``krea2-webui/scripts/tasks/_common.py::build_method_args``; the launch contract mirrors
``library/runtime/launch.py`` (direct ``python`` unless ``ANIMA_ACCELERATE_LAUNCH=1``).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KREA2_PACKAGE = ROOT / "library" / "krea2_train"
KREA2_CONFIGS = KREA2_PACKAGE / "configs"
KREA2_ENTRY = ROOT / "scripts" / "krea2" / "train.py"

ACCELERATE_LAUNCH_ENV = "ANIMA_ACCELERATE_LAUNCH"
ACCELERATE_NUM_PROCESSES_ENV = "ANIMA_ACCELERATE_NUM_PROCESSES"
ACCELERATE_MIXED_PRECISION_ENV = "ANIMA_ACCELERATE_MIXED_PRECISION"


def _env_flag(name: str) -> bool:
    return str(os.environ.get(name) or "").strip().lower() in {"1", "true", "yes", "on"}


def _python_exe() -> str:
    """Same interpreter chain the upstream task wrapper uses."""
    try:
        from scripts.tasks._common import PY  # noqa: PLC0415 - optional import

        return PY
    except Exception:  # noqa: BLE001 - the wrapper must work without the helper
        return sys.executable


def krea2_method() -> str | None:
    """Return the ``METHOD`` stem when it names a vendored Krea-2 method file."""
    method = str(os.environ.get("METHOD") or "").strip()
    if not method:
        return None
    subdir = str(os.environ.get("METHODS_SUBDIR") or "methods").strip()
    path = KREA2_CONFIGS / subdir / f"{method}.toml"
    if not path.is_file():
        return None
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError:
        return None
    family = str(data.get("model_family") or "").strip()
    return method if family == "krea2_raw" else None


def build_method_args(method: str, preset: str, extra: list[str]) -> list[str]:
    """``--method``/``--preset``/``--methods_subdir`` first, then user extra args."""
    args = ["--method", method, "--preset", preset]
    subdir = str(os.environ.get("METHODS_SUBDIR") or "").strip()
    if subdir:
        args += ["--methods_subdir", subdir]
    return [*args, *extra]


def build_launch_cmd(args: list[str]) -> list[str]:
    """Direct interpreter by default; accelerate only when explicitly requested."""
    py = _python_exe()
    entry = str(KREA2_ENTRY)
    if not _env_flag(ACCELERATE_LAUNCH_ENV):
        return [py, entry, *args]
    processes = str(os.environ.get(ACCELERATE_NUM_PROCESSES_ENV) or "1").strip() or "1"
    precision = str(os.environ.get(ACCELERATE_MIXED_PRECISION_ENV) or "bf16").strip() or "bf16"
    return [
        py,
        "-m",
        "accelerate.commands.launch",
        "--mixed_precision",
        precision,
        "--num_processes",
        processes,
        entry,
        *args,
    ]


def cmd_lora(extra) -> None:
    """Run Krea-2 training with the same argv shape ``tasks.py lora`` uses upstream."""
    preset = str(os.environ.get("PRESET") or "default").strip() or "default"
    method = krea2_method() or str(os.environ.get("METHOD") or "lora")
    args = build_method_args(method, preset, list(extra or []))
    cmd = build_launch_cmd(args)
    env = dict(os.environ)
    env.setdefault("ANIMA_CONFIGS_ROOT", str(KREA2_CONFIGS))
    print(f"[krea2] {subprocess.list2cmdline(cmd)}", flush=True)
    raise SystemExit(subprocess.run(cmd, cwd=str(ROOT), env=env).returncode)
