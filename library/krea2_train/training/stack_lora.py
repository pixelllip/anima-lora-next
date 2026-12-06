"""Style-in-the-loop LoRA stacking for character training.

Problem this solves
-------------------
A character LoRA trained alone on Krea-2 loses its identity details (fin ears,
eye colour, tail, ...) as soon as a style LoRA is stacked on top: the style
LoRA shifts the attention/MLP features the character delta was fitted on, and
the character residual no longer lands on the right features.

Training the character LoRA with a *frozen* style LoRA enabled turns that
failure into part of the objective: the character delta is optimised on the
style-shifted features, so at inference it can assert identity without undoing
the style.

Why "pinned" (style always on) is the mode that matters
-------------------------------------------------------
The dataset is drawn in *one* style and the captions never describe style, so
"identity" and "style" are the same unexplained residual for the loss. What the
frozen style LoRA does is decide whether the style part of that residual pays
off:

* ``prob < 1`` — on the style-off steps the character delta *must* reproduce the
  style, on the style-on steps reproducing it double-counts. The optimum is a
  compromise: ``Δ_char ≈ α·style + identity`` with ``α > 0``. At inference that
  ``α·style`` is dose-proportional, which is exactly the reported dead end —
  strength 1 overrides the user's style, lower strength drops identity.
* ``prob = 1`` and a fixed operating strength (``mode="pinned"``, or
  ``prob=1`` combined with ``stack_lora_strengths``) — style is present on every
  step, so any style in ``Δ_char`` is pure double-counting and the gradient
  pushes it to zero. ``Δ_char`` keeps only what the style LoRA does *not*
  explain: identity, plus the scene. At inference the user reproduces the
  trained stack (same style LoRA, same strength) and the two no longer compete.

Multiple styles should be cycled at their own pinned strengths so the delta also
becomes invariant to *which* style is loaded (each style shifts the features
differently; identity has to survive all of them).

This module only builds/attaches the frozen style networks and schedules their
per-step strength. The trainable character network is untouched: both are
ordinary additive LoRA forwards (``base + character + style``), so the existing
Krea-2 training path (``forward_for_loss``, block swap, grad checkpointing)
keeps working.

Scope: Krea-2 only for now. The composition mechanism is family-agnostic, but
Anima's text conditioning / adapter stack is not covered by the tests yet.
"""

from __future__ import annotations

import logging
import os
import random
import re
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

STACK_MODES = ("cycle", "random", "independent", "pinned")

_STRENGTH_SPLIT_RE = re.compile(r"[;,\s]+")


@dataclass
class StackLoraState:
    """Frozen style LoRAs attached during character training."""

    networks: list[Any]
    paths: list[str]
    prob: float
    strength_min: float
    strength_max: float
    warmup_steps: int
    seed: int
    mode: str = "cycle"
    strengths: tuple[float, ...] | None = None
    jitter: float = 0.0

    def __len__(self) -> int:
        return len(self.networks)

    def describe(self) -> str:
        if self.strengths is not None:
            label = "pinned" if self.mode == "pinned" else "fixed"
            values = "/".join(f"{s:g}" for s in self.strengths)
            strength = f"{label}={values}"
            if self.jitter > 0.0:
                strength += f"±{self.jitter * 100:g}%"
        else:
            strength = f"strength={self.strength_min:g}..{self.strength_max:g}"
        return (
            f"{len(self.networks)} frozen style LoRA(s), p={self.prob:g}, "
            f"{strength}, warmup={self.warmup_steps}, mode={self.mode}"
        )


def parse_stack_strengths(raw: Any) -> tuple[float, ...] | None:
    """Parse ``"1.25;1.0"`` / ``["1.25", "1.0"]`` into ``(1.25, 1.0)``."""
    if raw is None:
        return None
    if isinstance(raw, str):
        parts = [p for p in _STRENGTH_SPLIT_RE.split(raw) if p]
    else:
        parts = [str(p) for p in raw if str(p).strip()]
    if not parts:
        return None
    try:
        values = tuple(float(p) for p in parts)
    except ValueError as exc:  # pragma: no cover - defensive
        raise ValueError(f"stack_lora_strengths is not numeric: {raw!r}") from exc
    if any(v <= 0.0 for v in values):
        raise ValueError(f"stack_lora_strengths must be > 0 (got {values})")
    return values


def stack_lora_enabled(args) -> bool:
    paths = getattr(args, "stack_lora_paths", None) or []
    if not paths:
        return False
    mode = str(getattr(args, "stack_lora_mode", "cycle") or "cycle")
    if mode == "pinned":
        return True
    return float(getattr(args, "stack_lora_prob", 0.0) or 0.0) > 0.0


def _module_name_from_stem(stem: str) -> str:
    """``diffusion_model.blocks.0.attn.wq`` / ``lora_unet_blocks_0...`` → key."""
    if stem.startswith("lora_unet_"):
        return stem[len("lora_unet_") :]
    if stem.startswith("diffusion_model."):
        stem = stem[len("diffusion_model.") :]
    return stem.replace(".", "_")


def normalize_stack_lora_weights(raw: dict) -> dict:
    """Normalize a third-party checkpoint to the repo's ``lora_unet_*`` layout.

    ai-toolkit exports use ``diffusion_model.<path>.lora_A/lora_B`` without an
    alpha tensor; the repo's loader expects ``lora_unet_<path>.lora_down/up``
    plus ``.alpha``. Both PEFT (``lora_A/B``) and kohya (``lora_down/up``)
    spellings are accepted.
    """
    import torch

    out: dict = {}
    suffixes = (
        (".lora_A.weight", ".lora_down.weight"),
        (".lora_B.weight", ".lora_up.weight"),
        (".lora_down.weight", ".lora_down.weight"),
        (".lora_up.weight", ".lora_up.weight"),
    )
    for key, value in raw.items():
        if key.endswith(".alpha"):
            module = _module_name_from_stem(key[: -len(".alpha")])
            out[f"lora_unet_{module}.alpha"] = value
            continue
        for suffix, replacement in suffixes:
            if key.endswith(suffix):
                module = _module_name_from_stem(key[: -len(suffix)])
                out[f"lora_unet_{module}{replacement}"] = value
                break

    down_suffix = ".lora_down.weight"
    modules = {
        key[len("lora_unet_") : -len(down_suffix)]
        for key in out
        if key.startswith("lora_unet_") and key.endswith(down_suffix)
    }
    for module in modules:
        alpha_key = f"lora_unet_{module}.alpha"
        if alpha_key not in out:
            rank = out[f"lora_unet_{module}{down_suffix}"].shape[0]
            out[alpha_key] = torch.tensor(float(rank), dtype=torch.float32)
    return out


def build_stack_lora_networks(
    args,
    unet,
    accelerator,
    weight_dtype,
) -> StackLoraState | None:
    """Attach the configured style LoRAs as frozen additive patches.

    Must be called **after** the trainable character network has been applied to
    ``unet``: the style patch then wraps the character-patched forward, so the
    two deltas compose additively (``base + character + style``).

    Returns ``None`` when the feature is off.
    """
    paths = [str(p) for p in (getattr(args, "stack_lora_paths", None) or [])]
    prob = float(getattr(args, "stack_lora_prob", 0.0) or 0.0)
    if not stack_lora_enabled(args):
        return None

    strengths = parse_stack_strengths(getattr(args, "stack_lora_strengths", None))
    if strengths is not None and len(strengths) != len(paths):
        raise SystemExit(
            "stack_lora_strengths must have one value per stack_lora_paths entry "
            f"({len(strengths)} strengths vs {len(paths)} paths)"
        )
    jitter = float(getattr(args, "stack_lora_strength_jitter", 0.0) or 0.0)
    if not 0.0 <= jitter < 1.0:
        raise SystemExit("stack_lora_strength_jitter must be within [0, 1)")
    mode = str(getattr(args, "stack_lora_mode", "cycle") or "cycle")
    if mode == "pinned" and strengths is None:
        raise SystemExit(
            'stack_lora_mode="pinned" requires stack_lora_strengths '
            '(e.g. "1.25;1.0" — the strengths you actually run at inference)'
        )
    if mode == "pinned":
        # ``pinned`` means "every style on, every step": the probability knob
        # would let style-free steps back in, which is the failure mode this
        # mode exists to avoid.
        prob = 1.0

    from library.krea2_train.env import resolve_model_family

    family = resolve_model_family(args)
    if family != "krea2_raw":
        raise SystemExit(
            "stack_lora_paths is currently supported for model_family=krea2_raw "
            f"only (got {family!r})."
        )

    from safetensors import safe_open
    from safetensors.torch import load_file

    from library.krea2_train.networks import lora_anima

    networks = []
    for path in paths:
        if not os.path.exists(path):
            raise SystemExit(f"stack LoRA not found: {path}")
        with safe_open(path, "pt") as handle:
            metadata = dict(handle.metadata() or {})
        # Third-party (ai-toolkit) exports often omit the repo's family stamp.
        # ``ss_base_model_version`` still identifies them as Krea-2, and the
        # normalized weights are Krea-2 module names, so stamp the family here
        # instead of silently building an Anima target set. The same applies to
        # checkpoints from the anima-lora-next Krea-2 line, which only carry
        # ``modelspec.architecture = "krea2-raw/lora"``.
        if not metadata.get("ss_model_family"):
            stamps = (
                str(metadata.get("ss_base_model_version", "")),
                str(metadata.get("modelspec.architecture", "")),
            )
            if any(stamp.lower().startswith("krea2") for stamp in stamps):
                metadata["ss_model_family"] = "krea2_raw"
        metadata["ss_network_module"] = "networks.lora_anima"
        if metadata.get("ss_model_family") == "krea2_raw":
            # Third-party exports omit the family target containers; without
            # them the factory falls back to the Anima class name and builds
            # zero modules against a Krea-2 DiT.
            metadata.setdefault(
                "ss_unet_target_replace_modules", '["SingleStreamDiT"]'
            )
            metadata.setdefault("ss_text_encoder_target_replace_modules", "[]")
        weights_sd = normalize_stack_lora_weights(load_file(path))
        if not weights_sd:
            raise SystemExit(
                f"stack LoRA has no usable lora_unet_/diffusion_model_* tensors: {path}"
            )

        network, load_sd = lora_anima.create_network_from_weights(
            multiplier=1.0,
            file=path,
            ae=None,
            text_encoders=[],
            unet=unet,
            weights_sd=weights_sd,
            metadata=metadata,
            for_inference=True,
        )
        if getattr(getattr(network, "cfg", None), "model_family", None) != "krea2_raw":
            raise SystemExit(
                f"stack LoRA is not a Krea-2 checkpoint (ss_model_family != krea2_raw): {path}"
            )
        network.apply_to([], unet, apply_text_encoder=False, apply_unet=True)
        info = network.load_state_dict(load_sd, strict=False)
        if getattr(info, "unexpected_keys", None):
            logger.debug(
                "stack LoRA %s unexpected keys: %s", path, info.unexpected_keys[:5]
            )
        network.to(accelerator.device, dtype=weight_dtype)
        network.eval()
        for parameter in network.parameters():
            parameter.requires_grad_(False)
        network.set_multiplier(0.0)
        networks.append(network)
        logger.info("stack LoRA attached (frozen): %s", path)

    state = StackLoraState(
        networks=networks,
        paths=paths,
        prob=prob,
        strength_min=float(getattr(args, "stack_lora_strength_min", 0.5) or 0.5),
        strength_max=float(getattr(args, "stack_lora_strength_max", 1.0) or 1.0),
        warmup_steps=int(getattr(args, "stack_lora_warmup_steps", 0) or 0),
        seed=int(getattr(args, "seed", 0) or 0),
        mode=mode,
        strengths=strengths,
        jitter=jitter,
    )
    accelerator.print(f"stack LoRA: {state.describe()}")
    return state


def _strength_for(state: StackLoraState, index: int, rng: random.Random) -> float:
    """Multiplier for style ``index``: pinned value (with jitter) or sampled."""
    if state.strengths is not None:
        base = float(state.strengths[index])
        if state.jitter <= 0.0:
            return base
        return base * (1.0 + rng.uniform(-state.jitter, state.jitter))
    return rng.uniform(state.strength_min, state.strength_max)


def apply_stack_lora_state(state: StackLoraState | None, step: int) -> dict | None:
    """Set every frozen style LoRA's multiplier for this training step.

    Deterministic from ``(seed, step)`` so a resumed run replays the same
    schedule. Returns a small dict for logging, or ``None`` when disabled.
    """
    if state is None or not state.networks:
        return None

    if step < state.warmup_steps:
        for network in state.networks:
            network.set_multiplier(0.0)
        return {"active": False, "reason": "warmup", "step": step}

    rng = random.Random(state.seed * 1_000_003 + int(step))
    if state.mode == "pinned":
        # All styles on, each at its own operating strength. Style-free steps
        # are what let the character delta absorb the style, so there are none.
        active = []
        for index, network in enumerate(state.networks):
            strength = _strength_for(state, index, rng)
            network.set_multiplier(strength)
            active.append({"index": index, "strength": strength})
        return {
            "active": True,
            "active_styles": active,
            "mode": "pinned",
            "step": int(step),
        }

    if state.mode == "independent":
        # Each style is enabled independently. With two styles at p=0.5 this
        # covers 0 / 1 / 2 active styles (25% / 50% / 25%), including the
        # "KNP + twinbox together" stack used at inference.
        active = []
        for index, network in enumerate(state.networks):
            if rng.random() < state.prob:
                strength = _strength_for(state, index, rng)
                network.set_multiplier(strength)
                active.append({"index": index, "strength": strength})
            else:
                network.set_multiplier(0.0)
        return {
            "active": bool(active),
            "active_styles": active,
            "step": int(step),
        }

    if rng.random() >= state.prob:
        for network in state.networks:
            network.set_multiplier(0.0)
        return {"active": False, "reason": "prob", "step": step}

    if state.mode == "random":
        index = rng.randrange(len(state.networks))
    else:
        index = int(step) % len(state.networks)
    strength = _strength_for(state, index, rng)
    for position, network in enumerate(state.networks):
        network.set_multiplier(strength if position == index else 0.0)
    return {
        "active": True,
        "index": index,
        "path": state.paths[index],
        "strength": strength,
        "step": int(step),
    }
