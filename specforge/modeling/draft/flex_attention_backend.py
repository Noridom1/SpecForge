"""FlexAttention backend selection shared by DFlash training components."""

from __future__ import annotations

import json
import os
from typing import Optional

import torch

from specforge.torch_compat import patch_inductor_cutedsl_lowerings

_VALID_BACKENDS = {"AUTO", "TRITON", "FLASH", "TRITON_DECODE"}
_BACKEND_ENV = "SPECFORGE_FLEX_ATTENTION_BACKEND"
_KERNEL_OPTIONS_ENV = "SPECFORGE_FLEX_KERNEL_OPTIONS"
# Inductor's default flex backward tiles for head_dim > 128 need more than ~100 KB of shared
# memory per block (114,688 bytes at head_dim 256): fine on H100/H200 (227 KB) and A100
# (163 KB), "No valid triton configs" on sm_120 (RTX PRO 6000 / RTX 50xx, 99 KB).
_SMALL_SMEM_BYTES = 160 * 1024
_SMALL_SMEM_BWD_OPTIONS = {
    "bwd_BLOCK_M1": 32,
    "bwd_BLOCK_N1": 32,
    "bwd_BLOCK_M2": 32,
    "bwd_BLOCK_N2": 32,
    "bwd_num_stages": 1,
}


def flex_attention_backend() -> Optional[str]:
    backend = os.environ.get(_BACKEND_ENV, "").upper()
    if not backend:
        return None
    if backend not in _VALID_BACKENDS:
        raise ValueError(
            f"{_BACKEND_ENV} must be one of {sorted(_VALID_BACKENDS)}, "
            f"got {backend!r}"
        )
    if backend == "FLASH":
        patch_inductor_cutedsl_lowerings()
    return backend


def flex_attention_tile_options(head_dim: int, device: torch.device) -> dict:
    """Extra flex kernel options for this head size and device.

    ``SPECFORGE_FLEX_KERNEL_OPTIONS`` (a JSON object) wins when set. Otherwise heads wider
    than 128 on a GPU with less than 160 KB of shared memory per block get smaller backward
    tiles; everything else keeps Inductor's defaults (empty dict).
    """
    raw = os.environ.get(_KERNEL_OPTIONS_ENV, "").strip()
    if raw:
        opts = json.loads(raw)
        if not isinstance(opts, dict):
            raise ValueError(f"{_KERNEL_OPTIONS_ENV} must be a JSON object, got {raw!r}")
        return opts
    if head_dim <= 128 or device.type != "cuda":
        return {}
    props = torch.cuda.get_device_properties(device)
    smem = getattr(props, "shared_memory_per_block_optin", None)
    if smem is None or smem >= _SMALL_SMEM_BYTES:
        return {}
    return dict(_SMALL_SMEM_BWD_OPTIONS)


__all__ = ["flex_attention_backend", "flex_attention_tile_options"]
