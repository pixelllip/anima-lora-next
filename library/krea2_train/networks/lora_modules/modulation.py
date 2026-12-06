"""Trainable additive deltas on bare ``nn.Parameter`` modulation / norm terms.

## Why this module exists

In the Krea-2 single-stream DiT the *global tone mapping* — overall colour cast
and, above all, **contrast** — is not produced by any ``nn.Linear``. It is
produced by bare ``torch.nn.Parameter`` terms that sit next to the Linears:

* ``SimpleModulation.lin``       ``Parameter(2, dim)``   — ``scale`` (= contrast)
  and ``shift`` (= mean tone) for the output layer.
* ``DoubleSharedModulation.lin`` ``Parameter(6 * dim)``  — the same pair plus the
  gates, per block.
* ``RMSNorm.scale``              ``Parameter(dim)``      — used as ``weight = scale + 1``.

``library/models/krea2_raw/dit.py`` uses them like this::

    scale, shift = self.modulation(tvec)          # tvec + lin
    x = (1 + scale) * self.norm(x) + shift
    x = self.linear(x)

The LoRA targeting pass only ever adapts ``nn.Linear`` / ``nn.Conv2d``
(``networks/lora_anima/targeting.py``), and the base DiT is frozen
(``library/training/bootstrap.py``). So before this module the entire
additive-shift / contrast-scale space was unreachable: a character LoRA could
move the *mean* colour (via a delta on the output projection) but could never
change the *tone distribution* — which is exactly what reads as "the artist's
colouring".

The delta here is **full-rank and per-channel**, unlike a rank-16 LoRA on
``tproj.1`` (6144 -> 36864), the only indirect route to the same quantity. It is
also tiny: ~1.4M fp32 params (~5.6MB) for the whole model.

## Design notes

* Zero-init delta -> step 0 is bit-identical to the un-adapted model. The
  forward below re-implements the three target forwards rather than mutating the
  base parameter, so it stays traceable under ``torch.compile`` (rebinding a
  Parameter inside a compiled region does not).
  ``tests/test_modulation_delta.py`` pins the re-implementation against a
  parameter-rebind reference at zero *and* non-zero delta, so the duplicated
  math cannot silently drift from ``dit.py``.
* Detection is by **attribute signature** (``lin`` (2, d) / ``lin`` (6d,) /
  ``scale`` + ``features``) rather than class name: anima also defines a class
  called ``RMSNorm`` (``library/anima/models.py``), with a ``weight`` attribute
  and no ``scale``, so a class-name match would silently pull anima's compiled
  Q/K norms into scope.
* ``multiplier`` / ``enabled`` follow the network's LoRA multiplier, so
  inference-time strength still controls the delta.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

_KIND_PAIR = "pair_bias"
_KIND_FLAT = "flat_bias"
_KIND_NORM = "norm_scale"

MODULATION_DELTA_KINDS = (_KIND_PAIR, _KIND_FLAT, _KIND_NORM)


def classify_modulation_target(module: torch.nn.Module) -> str | None:
    """Return the delta kind for ``module``, or ``None`` if it is not a target."""
    lin = getattr(module, "lin", None)
    if isinstance(lin, torch.nn.Parameter):
        if lin.ndim == 2 and lin.shape[0] == 2:
            return _KIND_PAIR
        if lin.ndim == 1 and lin.numel() % 6 == 0:
            return _KIND_FLAT
        return None

    scale = getattr(module, "scale", None)
    features = getattr(module, "features", None)
    if (
        isinstance(scale, torch.nn.Parameter)
        and isinstance(features, int)
        and scale.ndim == 1
        and scale.numel() == features
    ):
        return _KIND_NORM
    return None


def base_parameter_name(kind: str) -> str:
    if kind not in MODULATION_DELTA_KINDS:
        raise ValueError(f"unknown modulation delta kind: {kind!r}")
    return "scale" if kind == _KIND_NORM else "lin"


class ModulationDeltaModule(torch.nn.Module):
    """Zero-init additive delta applied to one bare modulation/norm Parameter.

    ``forward`` mirrors the wrapped module's signature and return type, so the
    DiT call sites (``self.mod(vec)`` / ``self.norm(x)``) are unchanged.
    """

    def __init__(
        self,
        lora_name: str,
        org_module: torch.nn.Module,
        original_name: str,
        kind: str,
        *,
        multiplier: float = 1.0,
        lr_scale: float = 1.0,
    ) -> None:
        super().__init__()
        base_name = base_parameter_name(kind)
        base = getattr(org_module, base_name, None)
        if not isinstance(base, torch.nn.Parameter):
            raise ValueError(
                f"{original_name}: expected a Parameter named {base_name!r} for "
                f"kind {kind!r}, got {type(base).__name__}"
            )

        self.lora_name = lora_name
        self.original_name = original_name
        self.kind = kind
        self.base_name = base_name
        self.lr_scale = float(lr_scale)
        self.multiplier = float(multiplier)
        self.enabled = True

        # Constants captured now; the target module is released in ``apply_to``
        # so the frozen base weights never enter our state_dict.
        self.chunks = 2 if kind == _KIND_PAIR else 6
        self._features = int(getattr(org_module, "features", 0)) or None
        self._eps = float(getattr(org_module, "eps", 1e-5))
        if kind == _KIND_NORM and self._features is None:
            raise ValueError(f"{original_name}: norm_scale target has no `features`")

        self.delta = torch.nn.Parameter(torch.zeros_like(base))

        # A plain list holds the module without registering it as a submodule
        # (``nn.Module.__setattr__`` only special-cases Parameter/Module).
        self._target_ref = [org_module]

    # -- lifecycle ---------------------------------------------------------
    def apply_to(self) -> None:
        target = self._target_ref[0]
        base = getattr(target, self.base_name)
        # object.__setattr__ keeps the base Parameter out of self._parameters /
        # state_dict while still being reachable from forward.
        object.__setattr__(self, "_base_parameter", base)
        self.org_forward = target.forward
        target.forward = self.forward
        del self._target_ref

    def effective_base(self) -> torch.Tensor:
        """Base Parameter with this delta folded in (differentiable)."""
        base = getattr(self, "_base_parameter")
        if not self.enabled or self.multiplier == 0.0:
            return base
        delta = self.delta.to(device=base.device, dtype=base.dtype)
        if self.multiplier != 1.0:
            delta = delta * self.multiplier
        return base + delta

    # -- forward (mirrors the three wrapped forwards) ----------------------
    def forward(self, *args, **kwargs):
        lin = self.effective_base()

        if self.kind == _KIND_PAIR:
            # dit.py::SimpleModulation.forward
            out = args[0] + lin.unsqueeze(0)
            scale, shift = out.chunk(2, dim=1)
            return scale, shift

        if self.kind == _KIND_FLAT:
            # dit.py::DoubleSharedModulation.forward
            out = args[0] + lin
            return tuple(out.chunk(self.chunks, dim=-1))

        # dit.py::RMSNorm.forward — weight = scale + 1, fp32 rms_norm, restore dtype.
        x = args[0]
        t, dtype = x.float(), x.dtype
        t = F.rms_norm(t, (self._features,), eps=self._eps, weight=(lin.float() + 1.0))
        return t.to(dtype)

    # -- export ------------------------------------------------------------
    def baked_base_parameter(self) -> torch.Tensor:
        """The base Parameter with this delta folded in, detached (for merge)."""
        base = getattr(self, "_base_parameter")
        folded = self.effective_base().detach().to(dtype=base.dtype, device=base.device)
        return folded
