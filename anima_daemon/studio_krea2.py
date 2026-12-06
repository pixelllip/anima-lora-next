"""Studio's Krea-2 table <-> the vendored Krea-2 training chain.

``anima_daemon/studio.py`` used to write a flat ``krea2.toml`` for the hand-written
``library/krea2`` trainer. Krea-2 training is now ``library/krea2_train/`` -- a verbatim
vendor of ``krea2-webui``'s training path driven by the upstream
``base -> preset -> method`` config chain -- so the studio keeps its own form schema
(``krea2.toml``) and this module translates it into a per-project configs root:

    <project>/krea2-configs/base.toml          vendored base + the project's dataset paths
    <project>/krea2-configs/presets.toml       vendored presets, byte-identical
    <project>/krea2-configs/methods/<slug>.toml  form values in upstream CLI keys

The job then runs ``scripts/krea2/train.py --method <slug> --preset default`` with
``ANIMA_CONFIGS_ROOT`` pointing at that root -- the same invocation upstream uses.

Two things this module deliberately does *not* do: it never writes into
``library/krea2_train/**`` (generated, wiped by the next sync), and it never invents
training logic -- it only renames fields.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: Vendored config snapshot (``base.toml`` / ``presets.toml`` / ``methods/krea2*.toml``).
TEMPLATE_DIR = Path(__file__).resolve().parents[1] / "library" / "krea2_train" / "configs"

#: Machine-level safety defaults the 8 GB path needs and the vendored base.toml does not
#: set. They are *not* form fields: they encode findings recorded in
#: ``krea2-webui/docs/findings/krea2_4060_windows_host_ram.md`` (pinned D2H copies blow the
#: 23 GB host) and ``configs/methods/krea2_lora_4060_8gb.toml`` (sampling loads the 8.9 GB
#: text encoder next to the 6.6 GB DiT + block-swap masters).
SAFE_DEFAULTS: dict[str, Any] = {
    "dataloader_pin_memory": False,
    "persistent_data_loader_workers": False,
    "attn_mode": "torch",
    "torch_compile": False,
    "sample_prompts": "",
    "sample_at_first": False,
    "sample_every_n_epochs": 0,
    "sample_every_n_steps": 0,
}

#: Form fields kept for backward-compatible ``krea2.toml`` files but not read by the
#: vendored chain (they belonged to the hand-written trainer).
COMPAT_ONLY_FIELDS = (
    "device",
    "mem_cache_size",
    "sigma_min",
    "sigma_max",
    "weight_decay",
)


@dataclass
class TrainRequest:
    """The studio form's schema (one row per ``krea2.toml`` key)."""

    # identity
    output_name: str = "krea2_lora"
    model: str = "models/diffusion_models/krea2_raw_nf4_self_contained.safetensors"
    rank: int = 16
    alpha: float = 16.0
    target_preset: str = "krea2_full"  # krea2_full(264) | official(232) | attention(160)
    dropout: float = 0.0
    # data
    image_dir: str = "post_image_dataset/resized"
    cache: str = "post_image_dataset/lora"
    output: str = "output/ckpt_krea2/krea2_lora.safetensors"
    stack_lora_paths: str = ""
    stack_lora_mode: str = "cycle"
    stack_lora_strengths: str = ""
    stack_lora_strength_min: float = 0.3
    stack_lora_strength_max: float = 1.25
    stack_lora_strength_jitter: float = 0.0
    stack_lora_prob: float = 0.0
    stack_lora_warmup_steps: int = 50
    # budget
    max_steps: int = 20
    batch_size: int = 1
    lr: float = 1e-4
    lr_scheduler: str = "constant"
    warmup_steps: int = 0
    weight_decay: float = 0.0
    optimizer_type: str = "adamw"  # adamw | adamw8bit
    seed: int = 0
    sigma_min: float = 0.0
    sigma_max: float = 1.0
    # runtime
    blocks_to_swap: int = 26
    grad_checkpointing: bool = True
    device: str = "cuda"
    mem_cache_size: int = 8
    # save
    save_every_n_steps: int = 0
    save_last_n: int = 2
    log_every_n_steps: int = 1

    EXTRA_KEYS: tuple[str, ...] = field(default=(), init=False, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self) if f.init}

    @classmethod
    def load_config(cls, path: str | Path) -> "TrainRequest":
        """Read a saved ``krea2.toml``; unknown keys are an error, not a silent drop."""
        req = cls()
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise SystemExit(f"{path}: 未知键 {unknown}")
        for key, value in data.items():
            setattr(req, key, value)
        return req


def _output_parts(output: str, fallback_name: str) -> tuple[str, str]:
    path = Path(str(output or ""))
    name = path.stem or fallback_name
    return (str(path.parent) if str(path.parent) not in ("", ".") else "output/ckpt_krea2"), name


def method_values(values: dict[str, Any]) -> dict[str, Any]:
    """Translate the studio form into the upstream method-TOML key set."""
    model = str(values.get("model") or "")
    output_dir, output_name = _output_parts(str(values.get("output") or ""), str(values.get("output_name") or "krea2_lora"))
    out: dict[str, Any] = {
        "model_family": "krea2_raw",
        "pretrained_model_name_or_path": model,
        "network_dim": int(values.get("rank") or 16),
        "network_alpha": float(values.get("alpha") or 16.0),
        "krea2_target_preset": str(values.get("target_preset") or "krea2_full"),
        "network_dropout": float(values.get("dropout") or 0.0),
        "learning_rate": float(values.get("lr") or 1e-4),
        "lr_scheduler": str(values.get("lr_scheduler") or "constant"),
        "lr_warmup_steps": int(values.get("warmup_steps") or 0),
        "max_train_steps": int(values.get("max_steps") or 1),
        "optimizer_type": str(values.get("optimizer_type") or "adamw"),
        "seed": int(values.get("seed") or 0),
        "blocks_to_swap": int(values.get("blocks_to_swap") or 0),
        "gradient_checkpointing": bool(values.get("grad_checkpointing")),
        "save_last_n_steps": int(values.get("save_last_n") or 0),
        "log_every_n_steps": int(values.get("log_every_n_steps") or 1),
        "output_dir": output_dir,
        "output_name": output_name,
    }
    # `0` is not "off" for these two: the upstream CLI default is None and the save
    # cadence does `global_step % save_every_n_steps`, so an explicit 0 divides by zero.
    # Omit the key so the None default applies.
    if int(values.get("save_every_n_steps") or 0) > 0:
        out["save_every_n_steps"] = int(values["save_every_n_steps"])
    if "nf4" in Path(model).name.lower():
        # Self-contained NF4 v2: the same file is both the prequantized reference and the
        # load target (``weights.py`` recognises the layout and skips the bf16 payload).
        out["base_compute"] = "nf4"
        out["nf4_prequantized_path"] = model
    stack_paths = str(values.get("stack_lora_paths") or "").strip()
    if stack_paths:
        out.update(
            {
                "stack_lora_paths": stack_paths,
                "stack_lora_mode": str(values.get("stack_lora_mode") or "cycle"),
                "stack_lora_prob": float(values.get("stack_lora_prob") or 0.0),
                "stack_lora_strength_min": float(values.get("stack_lora_strength_min") or 0.3),
                "stack_lora_strength_max": float(values.get("stack_lora_strength_max") or 1.25),
                "stack_lora_warmup_steps": int(values.get("stack_lora_warmup_steps") or 0),
                "stack_lora_strength_jitter": float(values.get("stack_lora_strength_jitter") or 0.0),
            }
        )
        strengths = str(values.get("stack_lora_strengths") or "").strip()
        if strengths:
            out["stack_lora_strengths"] = strengths
    out.update(SAFE_DEFAULTS)
    return out


def _toml_str(text: str) -> str:
    return json.dumps(str(text), ensure_ascii=False)


def rewrite_base_paths(
    text: str,
    *,
    image_dir: str,
    cache_dir: str,
    batch_size: int,
) -> str:
    """Point the vendored ``base.toml`` at one project's images/caches.

    Only the four dataset lines change; every other byte (bucket ranges, mixed
    precision, network module, ...) stays the upstream default.
    """
    import re

    out: list[str] = []
    in_datasets = False
    batch_done = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_datasets = stripped == "[[datasets]]"
        if re.match(r"^\s*source_image_dir\s*=", line):
            out.append(f"source_image_dir = {_toml_str(image_dir)}")
            continue
        if re.match(r"^\s*resized_image_dir\s*=", line):
            out.append(f"resized_image_dir = {_toml_str(image_dir)}")
            continue
        if re.match(r"^\s*lora_cache_dir\s*=", line):
            out.append(f"lora_cache_dir = {_toml_str(cache_dir)}")
            continue
        if in_datasets and not batch_done and re.match(r"^\s*batch_size\s*=", line):
            out.append(f"batch_size = {int(batch_size)}")
            batch_done = True
            continue
        out.append(line)
    return "\n".join(out) + "\n"


def write_config_root(
    values: dict[str, Any],
    slug: str,
    root: Path,
    *,
    template_dir: Path | None = None,
) -> Path:
    """Materialise ``root`` (base/presets/methods) for one studio project."""
    import toml

    template = Path(template_dir or TEMPLATE_DIR)
    base_src = template / "base.toml"
    presets_src = template / "presets.toml"
    if not base_src.is_file() or not presets_src.is_file():
        raise FileNotFoundError(f"Krea-2 配置模板缺失：{template}")

    root.mkdir(parents=True, exist_ok=True)
    (root / "methods").mkdir(exist_ok=True)
    (root / "base.toml").write_text(
        rewrite_base_paths(
            base_src.read_text(encoding="utf-8"),
            image_dir=str(values.get("image_dir") or ""),
            cache_dir=str(values.get("cache") or ""),
            batch_size=int(values.get("batch_size") or 1),
        ),
        encoding="utf-8",
    )
    shutil.copyfile(presets_src, root / "presets.toml")
    method = root / "methods" / f"{slug}.toml"
    method.write_text(toml.dumps(method_values(values)), encoding="utf-8")
    return root
