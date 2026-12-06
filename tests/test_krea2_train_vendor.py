"""Guards for the vendored Krea-2 training chain (``library/krea2_train/``).

The chain is a verbatim copy of ``krea2-webui``'s training path, produced by
``scripts/krea2/sync_from_webui.py``. These tests keep it honest on CPU only:

1. the copy still matches its source (``--check``; skipped when the sibling checkout
   is absent, override with ``KREA2_WEBUI_SRC=<path>``);
2. the vendored config snapshot is the Krea-2 one and the method file selects the family;
3. ``tasks.py lora`` routes Krea-2 methods to the vendored entry with upstream's argv;
4. the entry point actually loads the whole chain (``--help``);
5. merged config parity: both repos produce the same ``--print-config`` output for the
   same METHOD/PRESET (paths/timestamps/git hash normalised away).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = ROOT.parent / "krea2-webui"
ENTRY = ROOT / "scripts" / "krea2" / "train.py"
CONFIGS = ROOT / "library" / "krea2_train" / "configs"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _source() -> Path:
    env = os.environ.get("KREA2_WEBUI_SRC")
    src = Path(env).expanduser() if env else DEFAULT_SRC
    if not (src / "library").is_dir():
        pytest.skip(f"krea2-webui checkout not found at {src} (set KREA2_WEBUI_SRC)")
    return src


def test_vendor_matches_source():
    src = _source()
    sys.path.insert(0, str(ROOT / "scripts" / "krea2"))
    try:
        import sync_from_webui  # noqa: PLC0415 - path-dependent on purpose
    finally:
        sys.path.pop(0)
    assert sync_from_webui.main(["--src", str(src), "--repo", str(ROOT), "--check"]) == 0


def test_config_snapshot_is_krea2():
    base = (CONFIGS / "base.toml").read_text(encoding="utf-8")
    # The snapshot keeps upstream's base.toml verbatim: Anima is the base family and the
    # method file flips it. If this line ever changes, the snapshot drifted to a fork.
    assert 'model_family = "anima"' in base
    method = (CONFIGS / "methods" / "krea2_lora.toml").read_text(encoding="utf-8")
    assert 'model_family = "krea2_raw"' in method
    assert 'timestep_sampling = "krea2_shift"' in method


def test_tasks_lora_routes_krea2_methods(monkeypatch):
    from scripts.tasks import krea2

    monkeypatch.setenv("METHOD", "krea2_lora")
    assert krea2.krea2_method() == "krea2_lora"
    args = krea2.build_method_args("krea2_lora", "low_vram_blockswap", ["--max_train_steps", "20"])
    assert args == [
        "--method",
        "krea2_lora",
        "--preset",
        "low_vram_blockswap",
        "--max_train_steps",
        "20",
    ]
    monkeypatch.setenv("METHOD", "lora")
    assert krea2.krea2_method() is None  # Anima method -> stays on upstream's trainer
    monkeypatch.setenv("METHOD", "does_not_exist")
    assert krea2.krea2_method() is None


def test_cmd_lora_dispatches_to_the_right_line(monkeypatch):
    """`tasks.py lora` must not send an Anima method to the Krea-2 chain (or vice versa)."""
    from scripts.tasks import krea2, training

    seen: dict[str, object] = {}
    monkeypatch.setattr(training, "train", lambda method, extra: seen.setdefault("upstream", method))
    monkeypatch.setattr(krea2, "cmd_lora", lambda extra: seen.setdefault("krea2", list(extra)))

    monkeypatch.setenv("METHOD", "krea2_lora")
    training.cmd_lora(["--max_train_steps", "3"])
    assert seen == {"krea2": ["--max_train_steps", "3"]}

    seen.clear()
    monkeypatch.setenv("METHOD", "lora")
    training.cmd_lora(["--max_train_steps", "3"])
    assert seen == {"upstream": "lora"}


def test_entry_loads_the_chain():
    assert ENTRY.is_file()
    proc = subprocess.run(
        [sys.executable, str(ENTRY), "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(ROOT),
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        timeout=900,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "--model_family" in proc.stdout
    assert "krea2_raw" in proc.stdout


def _print_config(repo: Path, entry: str) -> list[str]:
    proc = subprocess.run(
        [
            sys.executable,
            entry,
            "--method",
            "krea2_lora",
            "--preset",
            "default",
            "--methods_subdir",
            "methods",
            "--print-config",
            "--no-config-snapshot",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(repo),
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        timeout=900,
    )
    assert proc.returncode == 0, (proc.stdout[-2000:], proc.stderr[-2000:])
    out = []
    for line in proc.stdout.splitlines():
        if line.startswith("# Git:") or line.startswith("# Merged config"):
            continue
        if re.match(r"^\d{4}-\d{2}-\d{2} ", line):  # logger timestamp
            continue
        if " from " in line:  # provenance comment ("# --- from configs/base.toml ---")
            line = re.sub(r" from \S+ ---$", " from <config> ---", line)
        out.append(line)
    return out


def test_merged_config_matches_upstream():
    """Same METHOD/PRESET -> same merged config as krea2-webui (byte-for-byte)."""
    src = _source()
    upstream_entry = src / "train.py"
    if not upstream_entry.is_file():
        pytest.skip("upstream train.py missing")
    theirs = _print_config(src, "train.py")
    ours = _print_config(ROOT, "scripts/krea2/train.py")
    assert ours == theirs
