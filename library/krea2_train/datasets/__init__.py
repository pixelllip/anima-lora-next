# Dataset classes and utilities for Anima LoRA training.
# Re-exports all public names so `from library.datasets import X` works.
#
# Each name resolves lazily (PEP 562) the first time it's accessed, so importing
# the package — or a single light submodule like `library.datasets.buckets` —
# does NOT eagerly drag in the whole torch-backed dataset stack (image_utils /
# base / dreambooth / cache / loss_recorder all import torch). This keeps
# torch-free callers torch-free: notably the GUI process, which reads the bucket
# table (`from library.datasets.buckets import CONSTANT_TOKEN_BUCKETS`) on the UI
# thread and would otherwise pay a ~5-10s torch import on first use. Mirrors the
# lazy façade in `anima_lora/__init__.py`.

from __future__ import annotations

import importlib as _importlib

# export name -> dotted module that defines it
_ATTR_TO_MODULE: dict[str, str] = {
    # buckets
    "make_bucket_resolutions": "library.krea2_train.datasets.buckets",
    "BucketManager": "library.krea2_train.datasets.buckets",
    "BucketBatchIndex": "library.krea2_train.datasets.buckets",
    # subsets
    "split_train_val": "library.krea2_train.datasets.subsets",
    "ImageInfo": "library.krea2_train.datasets.subsets",
    "AugHelper": "library.krea2_train.datasets.subsets",
    "BaseSubset": "library.krea2_train.datasets.subsets",
    "DreamBoothSubset": "library.krea2_train.datasets.subsets",
    # image_utils
    "IMAGE_EXTENSIONS": "library.krea2_train.datasets.image_utils",
    "IMAGE_TRANSFORMS": "library.krea2_train.datasets.image_utils",
    "TEXT_ENCODER_OUTPUTS_CACHE_SUFFIX": "library.krea2_train.datasets.image_utils",
    "TEXT_ENCODER_OUTPUTS_CACHE_SUFFIX_SD3": "library.krea2_train.datasets.image_utils",
    "load_image": "library.krea2_train.datasets.image_utils",
    "trim_and_resize_if_required": "library.krea2_train.datasets.image_utils",
    "load_images_and_masks_for_caching": "library.krea2_train.datasets.image_utils",
    "cache_batch_latents": "library.krea2_train.datasets.image_utils",
    "save_text_encoder_outputs_to_disk": "library.krea2_train.datasets.image_utils",
    "load_text_encoder_outputs_from_disk": "library.krea2_train.datasets.image_utils",
    "glob_images": "library.krea2_train.datasets.image_utils",
    "glob_images_pathlib": "library.krea2_train.datasets.image_utils",
    "is_disk_cached_latents_is_expected": "library.krea2_train.datasets.image_utils",
    "ImageLoadingDataset": "library.krea2_train.datasets.image_utils",
    # base / concrete datasets
    "BaseDataset": "library.krea2_train.datasets.base",
    "DreamBoothDataset": "library.krea2_train.datasets.dreambooth",
    "DatasetGroup": "library.krea2_train.datasets.group",
    "MinimalDataset": "library.krea2_train.datasets.minimal",
    "load_arbitrary_dataset": "library.krea2_train.datasets.minimal",
    "debug_dataset": "library.krea2_train.datasets.minimal",
    "collator_class": "library.krea2_train.datasets.collator",
    # cache (general train-cache reader)
    "BucketBatchSampler": "library.krea2_train.datasets.cache",
    "CachedDataset": "library.krea2_train.datasets.cache",
    "LossRecorder": "library.krea2_train.training.loss_recorder",
}


def __getattr__(name: str):
    module = _ATTR_TO_MODULE.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(_importlib.import_module(module), name)


def __dir__() -> list[str]:
    return sorted(__all__)


__all__ = list(_ATTR_TO_MODULE.keys())
