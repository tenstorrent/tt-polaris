#!/usr/bin/env python
# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Dual-mode Qwen3.5-9B vision tower runner (one image).

Mirrors tt-metal models/demos/blackhole/qwen36/tt/vision/model.py DropInVisionTransformer.forward with
host_trim=True (the get_image_features serving path, tt/model.py:375): patches are padded to the next multiple
of 2048, the blocks and the patch merger run on the padded length, and the merged rows are trimmed on the host
afterwards (not modelled; it is not a device op).

Host-side inputs (HF patch_embed + fast_pos_embed_interpolate, cos/sin tables) are not device ops. TT-Polaris
creates the resulting device tensors directly with the same shape, dtype and layout. On HW the cos/sin tables
come from the tt-metal host code; the patch embeddings are random, because patch_embed needs the HF checkpoint
that this config-only port does not load.
"""
import math
import os
import sys
from typing import Any

sys.path.append(os.path.join(os.path.dirname(__file__), '../../..'))

from loguru import logger

from workloads.ttnn.qwen35_dualmode.model_config import IS_POLARIS, Qwen35VisionArgs
from workloads.ttnn.qwen35_dualmode.vision import VisionTransformer, padded_seq_len

if IS_POLARIS:
    import ttsim.front.ttnn as ttnn
else:
    import ttnn  # type: ignore[import-not-found, no-redef]


def _polaris_inputs(args: Qwen35VisionArgs, device: Any, seq_len: int) -> tuple[Any, list[Any]]:
    """Device tensors the HW host code uploads: x [1,1,S,hidden], cos/sin [1,1,S,head_dim], bf16 TILE DRAM."""
    def _dev(shape: list[int]) -> Any:
        t = ttnn.zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        t._memory_config = ttnn.DRAM_MEMORY_CONFIG
        return t
    x = _dev([1, 1, seq_len, args.hidden_size])
    rot_mats = [_dev([1, 1, seq_len, args.head_dim]), _dev([1, 1, seq_len, args.head_dim])]
    return x, rot_mats


def _hw_inputs(args: Qwen35VisionArgs, device: Any, image_patches: int, seq_len: int) -> tuple[Any, list[Any]]:
    """tt/vision/model.py:247-291 host preprocessing for a square image of image_patches patches."""
    import torch  # type: ignore[import-not-found]
    from models.demos.blackhole.qwen36.tt.vision.functional import (  # type: ignore[import-not-found]
        qwen3_5_vision_transformer_preprocess,
    )
    from models.ttt_compat.tt.load_checkpoints import (  # type: ignore[import-not-found]
        convert_rope_style_hf_to_meta,
    )

    side = math.isqrt(image_patches)
    if side * side != image_patches or side % args.spatial_merge_size != 0:
        raise ValueError(f'image_patches ({image_patches}) must be a square grid with sides divisible by '
                         f'spatial_merge_size ({args.spatial_merge_size}) on HW')
    grid_thw = torch.tensor([[1, side, side]])
    _, (cos, sin) = qwen3_5_vision_transformer_preprocess(
        seq_len=image_patches, grid_thw=grid_thw, head_dim=args.head_dim,
        spatial_merge_size=args.spatial_merge_size,
    )
    cos, sin = convert_rope_style_hf_to_meta(cos, sin)
    pad_rows = seq_len - image_patches
    cos = torch.nn.functional.pad(cos, (0, 0, 0, pad_rows), value=1).unsqueeze(0).unsqueeze(0)
    sin = torch.nn.functional.pad(sin, (0, 0, 0, pad_rows), value=0).unsqueeze(0).unsqueeze(0)
    rot_mats = [ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device) for t in (cos, sin)]

    # Stand-in for reference_model.patch_embed(pixel_values) + fast_pos_embed_interpolate(grid_thw).
    patch_input = torch.randn(image_patches, args.hidden_size)
    x = torch.nn.functional.pad(patch_input, (0, 0, 0, pad_rows)).unsqueeze(0).unsqueeze(0)
    x = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG)
    return x, rot_mats


def run_qwen35_dualmode_vision(wlname: str, device: Any, cfg: dict) -> Any:
    """Build the vision tower graph. cfg: image_patches (unpadded patch count, default 1024 = 512x512 at
    patch 16), n_layers (default 27). Returns the merger output [1, 1, S/4, out_hidden] for S padded patches."""
    assert isinstance(cfg, dict), 'cfg must be a dictionary'
    assert isinstance(wlname, str), 'wlname must be a string'
    args = Qwen35VisionArgs()
    image_patches = cfg.get('image_patches', 1024)
    if not isinstance(image_patches, int) or isinstance(image_patches, bool) or image_patches <= 0:
        raise ValueError(f'image_patches must be a positive int, got {image_patches!r}')
    n_layers = cfg.get('n_layers', args.depth)
    if not isinstance(n_layers, int) or isinstance(n_layers, bool) or not 0 < n_layers <= args.depth:
        raise ValueError(f'n_layers must be an int in 1..{args.depth}, got {n_layers!r}')
    seq_len = padded_seq_len(image_patches)
    logger.info(f'{wlname}: Qwen3.5-9B vision, {image_patches} patches padded to {seq_len}, {n_layers} layers')

    model = VisionTransformer(args, device, n_layers=n_layers)
    if IS_POLARIS:
        x, rot_mats = _polaris_inputs(args, device, seq_len)
    else:
        x, rot_mats = _hw_inputs(args, device, image_patches, seq_len)
    out = model.forward(x, rot_mats)

    merge = args.spatial_merge_size ** 2
    expected = [1, 1, seq_len // merge, args.out_hidden_size]
    if [int(d) for d in out.shape] == expected:
        logger.info(f'Output shape is correct {expected}')
    else:
        logger.warning(f'Output shape {list(out.shape)} != expected {expected}')
    return out


if __name__ == '__main__':
    dev = ttnn.open_device(device_id=0)
    run_qwen35_dualmode_vision('qwen35_dualmode_vision', dev, {'image_patches': 1024, 'n_layers': 27})
