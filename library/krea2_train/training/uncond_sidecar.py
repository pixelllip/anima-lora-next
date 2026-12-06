"""Lazy staging/loading of the T5('') uncond crossattn sidecar."""

from __future__ import annotations

import argparse
import logging

import torch

logger = logging.getLogger(__name__)


def ensure_uncond_crossattn(
    trainer,
    args: argparse.Namespace,
    accelerator,
    weight_dtype: torch.dtype,
) -> None:
    """Lazily load the T5("") crossattn sidecar onto ``trainer._state.uncond_crossattn_1``.

    Primary producer is ``make preprocess-te`` (drops the file at
    ``post_image_dataset/_anima_uncond_te.safetensors``); this method is
    the fallback that stages on demand if a training run was kicked off
    without the preprocess step.
    """
    if trainer._state.uncond_crossattn_1 is not None:
        return
    from library.krea2_train.inference.uncond import (
        DEFAULT_UNCOND_DIR,
        default_uncond_path,
        load_uncond_crossattn,
        stage_uncond_sidecar,
    )

    sidecar = default_uncond_path()
    if not sidecar.exists():
        logger.info(
            f"T5('') uncond sidecar missing at {sidecar} — staging "
            f"on demand (would normally be produced by `make preprocess-te`)."
        )
        stage_uncond_sidecar(
            DEFAULT_UNCOND_DIR,
            qwen3_path=args.qwen3,
            dit_path=args.pretrained_model_name_or_path,
            t5_tokenizer_path=getattr(args, "t5_tokenizer_path", None),
            seq_len=512,
            overwrite=False,
        )
    trainer._state.uncond_crossattn_1 = load_uncond_crossattn(
        str(sidecar), device=accelerator.device, dtype=weight_dtype
    )
    logger.info(
        f"T5('') uncond loaded: {sidecar} "
        f"shape={tuple(trainer._state.uncond_crossattn_1.shape)}"
    )


def ensure_krea2_uncond(
    trainer,
    args: argparse.Namespace,
    accelerator,
    weight_dtype: torch.dtype,
) -> None:
    """Lazily load the Krea-2 empty-prompt condition onto ``_state.krea2_uncond_te``.

    Anima's T5("") sidecar is 1024-wide and therefore useless here: Krea-2 takes
    Qwen3-VL hidden states (dim 2560) through a different template.  The Krea-2
    analogue is produced by
    ``scripts.krea2.preprocess_te_cache --write_uncond_sidecar``.

    Fail-closed on a missing/stale sidecar: the whole point of enabling caption
    dropout is that dropped rows stay in distribution, and silently falling back
    to the all-zeros block would train against a condition inference never uses.
    The text encoder is gone by this point, so the run cannot stage it itself.
    """
    if trainer._state.krea2_uncond_te is not None:
        return
    from library.krea2_train.models.krea2_raw.uncond import (
        default_krea2_uncond_path,
        load_krea2_uncond,
        uncond_prompt_of,
    )

    sidecar = default_krea2_uncond_path()
    if not sidecar.exists():
        raise FileNotFoundError(
            "Krea-2 caption dropout needs the empty-prompt condition sidecar "
            f"at {sidecar}, but it is missing. Build it once (caches are "
            "reused) with:\n"
            "  python -m scripts.krea2.preprocess_te_cache --dir <view> "
            "--cache_dir <cache> --qwen3 <qwen3vl.safetensors> --device cpu "
            "--write_uncond_sidecar\n"
            "Alternatively set caption_dropout_rate = 0.0 to train without it."
        )
    trainer._state.krea2_uncond_te = load_krea2_uncond(
        sidecar, device=accelerator.device, dtype=weight_dtype
    )
    hiddens, mask = trainer._state.krea2_uncond_te
    logger.info(
        "Krea-2 uncond text condition loaded: %s prompt=%r shape=%s valid_tokens=%d",
        sidecar,
        uncond_prompt_of(sidecar),
        tuple(hiddens.shape),
        int(mask.sum()),
    )
