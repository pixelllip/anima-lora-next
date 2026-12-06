"""Build orchestration for Krea-2 bare-Parameter modulation/norm deltas.

Split out of ``builders.py`` (anti-god-code: ``builders.py`` is already the
network-level orchestration facade) because the target discovery here is
*class-agnostic* — it walks every ``named_modules()`` and matches on attribute
signature, which is a different mechanism from the Linear/Conv targeting in
``targeting.py``.
"""

from __future__ import annotations

import logging
import re

import torch

from library.krea2_train.networks.lora_modules.modulation import (
    ModulationDeltaModule,
    classify_modulation_target,
)


def create_modulation_deltas(
    network,
    unet,
    *,
    cfg,
    multiplier: float,
    logger: logging.Logger,
) -> None:
    """Populate ``network.modulation_deltas`` from the cfg's modulation knobs.

    No-op unless ``cfg.train_modulation`` is set, so every existing recipe keeps
    a byte-identical module set / checkpoint layout.
    """
    network.modulation_deltas = torch.nn.ModuleDict()
    if not getattr(cfg, "train_modulation", False):
        return

    pattern = getattr(cfg, "modulation_targets", None)
    regex = re.compile(pattern) if pattern else None
    # From-weights path: exact sanitised key set recovered from the checkpoint.
    # Wins over signature+regex discovery so a regex-restricted checkpoint does
    # not reload as a superset with zeroed extras.
    explicit = getattr(cfg, "modulation_names", None)
    explicit_keys = set(explicit) if explicit else None

    for name, module in unet.named_modules():
        if not name:
            continue
        kind = classify_modulation_target(module)
        if kind is None:
            continue
        key = name.replace(".", "_")
        if explicit_keys is not None:
            if key not in explicit_keys:
                continue
        elif regex is not None and not regex.fullmatch(name):
            continue

        if key in network.modulation_deltas:
            raise ValueError(
                f"modulation delta name collision after sanitising: {name!r} -> {key!r}"
            )
        delta = ModulationDeltaModule(
            lora_name=f"modulation_{key}",
            org_module=module,
            original_name=name,
            kind=kind,
            multiplier=multiplier,
            lr_scale=float(getattr(cfg, "modulation_lr_scale", 1.0)),
        )
        network.modulation_deltas[key] = delta

    total = sum(d.delta.numel() for d in network.modulation_deltas.values())
    kinds: dict[str, int] = {}
    for d in network.modulation_deltas.values():
        kinds[d.kind] = kinds.get(d.kind, 0) + 1
    logger.info(
        "Modulation deltas (train_modulation): %d targets, %s params "
        "(%.1fMB fp32), lr scale x%g, targets=%r",
        len(network.modulation_deltas),
        f"{total:,}",
        total * 4 / 1024**2,
        float(getattr(cfg, "modulation_lr_scale", 1.0)),
        explicit if explicit_keys is not None else pattern,
    )
    for kind, count in sorted(kinds.items()):
        logger.info("  %s: %d", kind, count)


def apply_modulation_deltas(network) -> None:
    for delta in getattr(network, "modulation_deltas", {}).values():
        delta.apply_to()


def bake_modulation_deltas(unet, network) -> int:
    """Fold every delta into its base Parameter in-place. Returns bake count.

    The delta is purely additive on an existing Parameter, so this is exact and
    needs no new loader on the consumer side (ComfyUI's weight patcher only
    understands LoRA deltas on Linear/Conv weights).
    """
    deltas = getattr(network, "modulation_deltas", None)
    if not deltas:
        return 0
    baked = 0
    for delta in deltas.values():
        target = unet.get_submodule(delta.original_name)
        base_name = delta.base_name
        base = getattr(target, base_name)
        folded = delta.baked_base_parameter()
        with torch.no_grad():
            base.copy_(folded)
        # Disable afterwards so the live model and the baked export agree
        # (otherwise the delta would be counted twice until the next reload).
        delta.enabled = False
        baked += 1
    return baked
