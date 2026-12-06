"""Regularization helpers for the LoRA-family network facade."""

import torch

# The Frobenius norm of the effective delta is computed through the rank-r Gram
# identity instead of materializing ``up @ down``:
#
#     ||B A||_F^2 = tr(A^T B^T B A) = sum((B^T B) * (A A^T))
#
# with ``B`` (out, r) and ``A`` (r, in). The temporaries are (r, r) — a few KB
# at training ranks — instead of a full (out, in) matrix. The explicit product
# was a real VRAM hazard on small cards once the target set grew: Krea-2's
# ``tproj.1`` (6144 -> 36864) costs 864 MiB in fp32, which pushed an 8 GB card
# over the WDDM ceiling on the very first step. Rank is independent of the
# weight shape, so the identity's cost does not scale with layer width.
_GRAM_MAX_ITEMS = 64 * 1024 * 1024  # keep the explicit fallback off huge convs


def _updown_frobenius_norm(up: torch.Tensor, down: torch.Tensor):
    """``||up @ down||_F`` as a 0-dim fp32 tensor, or ``None`` if unsupported.

    Covers the plain-Linear and 1x1-conv layouts (the two that reduce to a
    matrix product). Grouped / 3x3 convolutions keep the explicit path, since
    the identity does not apply to their sum-of-convolutions form.
    """
    b, a = up, down
    if b.dim() == 4 and b.shape[2:] == (1, 1):
        b = b.squeeze(2).squeeze(2)
    if a.dim() == 4 and a.shape[2:] == (1, 1):
        a = a.squeeze(2).squeeze(2)
    if b.dim() != 2 or a.dim() != 2 or b.shape[1] != a.shape[0]:
        return None
    if a.numel() > _GRAM_MAX_ITEMS:
        return None
    b = b.to(torch.float32)
    a = a.to(torch.float32)
    gram_up = b.transpose(0, 1) @ b  # (r, r)
    gram_down = a @ a.transpose(0, 1)  # (r, r)
    squared = (gram_up * gram_down).sum()
    return squared.clamp_min(0.0).sqrt()


def apply_max_norm_regularization(network, max_norm_value, device):
    if getattr(network.cfg, "use_dora", False):
        return 0, 0, 0

    downkeys = []
    upkeys = []
    alphakeys = []
    norms = []
    keys_scaled = 0

    state_dict = network.state_dict()
    for key in state_dict.keys():
        if "lora_down" in key and "weight" in key:
            downkeys.append(key)
            upkeys.append(key.replace("lora_down", "lora_up"))
            alphakeys.append(key.replace("lora_down.weight", "alpha"))

    for i in range(len(downkeys)):
        down = state_dict[downkeys[i]].to(device)
        up = state_dict[upkeys[i]].to(device)
        alpha = state_dict[alphakeys[i]].to(device)
        dim = down.shape[0]
        scale = alpha / dim

        # Unscaled ||up @ down||_F: Gram identity when the layout allows it,
        # explicit product otherwise.
        raw = _updown_frobenius_norm(up, down)
        if raw is None:
            if up.shape[2:] == (1, 1) and down.shape[2:] == (1, 1):
                updown = (
                    (up.squeeze(2).squeeze(2) @ down.squeeze(2).squeeze(2))
                    .unsqueeze(2)
                    .unsqueeze(3)
                )
            elif up.shape[2:] == (3, 3) or down.shape[2:] == (3, 3):
                updown = torch.nn.functional.conv2d(
                    down.permute(1, 0, 2, 3), up
                ).permute(1, 0, 2, 3)
            else:
                updown = up @ down
            raw = updown.to(torch.float32).norm()
            del updown

        raw = raw * scale

        norm = raw.clamp(min=max_norm_value / 2)
        desired = torch.clamp(norm, max=max_norm_value)
        ratio = desired.cpu() / norm.cpu()
        sqrt_ratio = ratio**0.5
        if ratio != 1:
            keys_scaled += 1
            state_dict[upkeys[i]] *= sqrt_ratio
            state_dict[downkeys[i]] *= sqrt_ratio
        scalednorm = raw * ratio
        norms.append(scalednorm.item())

    return keys_scaled, sum(norms) / len(norms), max(norms)
