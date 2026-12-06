"""Krea-2 training entry -- the same CLI as ``krea2-webui``'s ``train.py``.

The whole chain (``train.py`` + ``library/training/**`` + ``networks/lora_anima/**`` ...)
lives verbatim in ``library/krea2_train/``; see ``scripts/krea2/sync_from_webui.py``.
This file owns no training logic. It only:

1. puts the repo root on ``sys.path`` so ``library.krea2_train`` resolves;
2. points the vendored config chain at its own snapshot
   (``library/krea2_train/configs/{base.toml,presets.toml,methods/krea2*.toml}``) via
   ``ANIMA_CONFIGS_ROOT``, so this repo's upstream-Anima ``configs/`` tree is never
   overlaid by Krea-2 keys;
3. runs the vendored ``train.py`` as ``__main__``.

Invocation is therefore identical to upstream:

    python tasks.py lora METHOD=krea2_lora_4060_8gb PRESET=low_vram_blockswap
    python scripts/krea2/train.py --method krea2_lora_4060_8gb --preset default
    python scripts/krea2/train.py --method krea2_lora --preset default --max_train_steps 20
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Only set when the caller has not chosen a configs root: an explicit ANIMA_CONFIGS_ROOT
# still wins, exactly like upstream's precedence (settings file > env > default).
os.environ.setdefault(
    "ANIMA_CONFIGS_ROOT", str(ROOT / "library" / "krea2_train" / "configs")
)

from library.krea2_train.config import io as _config_io  # noqa: E402  (needs sys.path set)

_VENDOR = "library.krea2_train"


def _host_name(vendor_name: str) -> str | None:
    """``library.krea2_train.networks.lora_anima`` -> ``networks.lora_anima``."""
    rest = vendor_name[len(_VENDOR) + 1:]
    if not rest or rest == "train":
        return None  # the vendored ``train.py`` is the entry, not a library module
    if rest == "networks" or rest.startswith("networks."):
        return rest
    return f"library.{rest}"


def _install_vendor_aliases() -> None:
    """Publish the vendored ``networks`` tree under the upstream module names.

    ``training/bootstrap.py`` resolves the adapter with
    ``import_module(args.network_module)``, and the config says ``"networks.lora_anima"``.
    Publishing *the same module objects* under ``networks.*`` (instead of rewriting the
    config string) keeps saved metadata byte-equal to upstream -- ``ss_network_module``
    still reads ``networks.lora_anima`` -- while the class that loads is the vendored one.

    Everything else that used to be string-driven (the lazy
    ``symbol -> "library.datasets.<module>"`` map in ``datasets/__init__.py``) is rewritten
    to the vendored path at sync time, so no ``library.*`` aliasing is needed.
    """
    import importlib
    import pkgutil

    root = f"{_VENDOR}.networks"
    package = importlib.import_module(root)
    sys.modules.setdefault("networks", package)
    for info in pkgutil.walk_packages(package.__path__, root + "."):
        host = info.name[len(_VENDOR) + 1:]
        if host in sys.modules:
            continue  # never shadow something this process already loaded
        try:
            module = importlib.import_module(info.name)
        except Exception:  # noqa: BLE001 - optional backends (flash-attn, ...) may be absent
            continue
        sys.modules[host] = module


_install_vendor_aliases()

_CONFIGS_ROOT = os.environ["ANIMA_CONFIGS_ROOT"]


def _point_config_chain_at_snapshot() -> None:
    """Make every config lookup read the vendored snapshot, not this repo's ``configs/``.

    Upstream resolves both the ``base -> preset -> method`` merge and the dataset
    blueprint from a repo-relative ``configs/``. In this repo that directory belongs to the
    upstream Anima line, so both lookups are redirected at the snapshot. Only the
    *directory* changes; the merge/sanitize code is untouched, and the vendored files stay
    byte-identical (apart from the three depth patches the sync tool records).

    ``training/bootstrap.py`` imports ``load_dataset_config_from_base`` by name, so the
    module attribute there needs the same wrapper.
    """
    import library.krea2_train.config.io as io_mod
    import library.krea2_train.training.bootstrap as bs_mod

    _dataset_loader = io_mod.load_dataset_config_from_base

    def load_dataset_config_from_base(*args, **kwargs):
        kwargs.setdefault("configs_dir", _CONFIGS_ROOT)
        return _dataset_loader(*args, **kwargs)

    io_mod.load_dataset_config_from_base = load_dataset_config_from_base
    if hasattr(bs_mod, "load_dataset_config_from_base"):
        bs_mod.load_dataset_config_from_base = load_dataset_config_from_base

    _chain = io_mod.load_method_preset

    def load_method_preset(method, preset, **kwargs):
        kwargs.setdefault("configs_dir", _CONFIGS_ROOT)
        return _chain(method, preset, **kwargs)

    io_mod.load_method_preset = load_method_preset


_point_config_chain_at_snapshot()

if __name__ == "__main__":
    runpy.run_module("library.krea2_train.train", run_name="__main__", alter_sys=True)
