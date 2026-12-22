#!/usr/bin/env python
# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Dual-mode Qwen3.5-9B text PREFILL runner (single device, batch 1, paged KV cache).

Mirrors how tt-metal models/demos/blackhole/qwen36/demo/text_demo.py _run_traced_generation drives prefill on one
P150: a prompt shorter than the 2048-token chunk runs one masked fixed-bucket forward (tt/model.py
prefill_masked_bucket); a longer prompt replays the 2048-token chunk forward once per full chunk and finishes with a
masked bucket for the remainder, or with a row slice when it ends on a chunk boundary (tt/model.py
prefill_traced_chunked). Each traced replay is built here as one eager pass of the same ops. The next-token argmax is
on the host and is not an op. TT-Polaris extracts the WorkloadGraph from the device after this returns.

cfg: bs (1), n_layers (32), seq_len (prompt length, 128), max_seq_len (KV-cache positions, 4096, a multiple of 64).
"""
import os
import sys
from typing import Any

sys.path.append(os.path.join(os.path.dirname(__file__), '../../..'))

from loguru import logger

from workloads.ttnn.qwen35_dualmode.model import Qwen35Model, host_tensor, mask_bucket_for
from workloads.ttnn.qwen35_dualmode.model_config import KV_BLOCK_SIZE, PREFILL_CHUNK, Qwen35Args

IS_POLARIS = os.getenv('IRD_ARCH_NAME', '') == ''
if IS_POLARIS:
    import ttsim.front.ttnn as ttnn
else:
    import ttnn  # type: ignore[import-not-found, no-redef]


def int_input(shape: list[int], dtype: Any, device: Any, values: Any = None) -> Any:
    """A ROW_MAJOR integer host input (tokens, positions, page tables). values: a torch int tensor (HW only)."""
    if IS_POLARIS or values is not None:
        return host_tensor(shape, dtype, ttnn.ROW_MAJOR_LAYOUT, device, values)
    import torch  # type: ignore[import-not-found]
    return host_tensor(shape, dtype, ttnn.ROW_MAJOR_LAYOUT, device, torch.zeros(shape, dtype=torch.int32))


def page_table_cols(num_blocks: int, blk0: int, blk_end: int, device: Any) -> Any:
    """Columns [blk0, blk_end) of the identity page table arange(num_blocks) (text_demo.py:1467), [1, n] int32."""
    if IS_POLARIS:
        return int_input([1, blk_end - blk0], ttnn.int32, device)
    import torch  # type: ignore[import-not-found]
    cols = torch.arange(num_blocks, dtype=torch.int32).unsqueeze(0)[:, blk0:blk_end].contiguous()
    return int_input([1, blk_end - blk0], ttnn.int32, device, cols)


def common_config(cfg: dict) -> tuple[int, int]:
    """(n_layers, max_seq_len) after validating bs, n_layers and max_seq_len."""
    if cfg.get('bs', 1) != 1:
        raise ValueError(f"single-device Qwen3.5-9B runs batch 1, got bs={cfg.get('bs')}")
    n_layers = cfg.get('n_layers', 32)
    if not isinstance(n_layers, int) or not 1 <= n_layers <= 32:
        raise ValueError(f'n_layers must be an integer in [1, 32], got {n_layers!r}')
    max_seq_len = cfg.get('max_seq_len', 4096)
    if not isinstance(max_seq_len, int) or max_seq_len <= 0 or max_seq_len % KV_BLOCK_SIZE:
        raise ValueError(f'max_seq_len must be a positive multiple of {KV_BLOCK_SIZE}, got {max_seq_len!r}')
    return n_layers, max_seq_len


def _masked_bucket(model: Qwen35Model, device: Any, actual_len: int, chunk_start: int, num_blocks: int,
                   page_table: Any) -> Any:
    """model.py:3665 prefill_masked_bucket + :3464 _forward_prefill_chunk_masked for one segment."""
    bucket = mask_bucket_for(actual_len)
    tokens = int_input([1, bucket], ttnn.uint32, device)
    cos, sin = model.prefill_rot_mats(chunk_start, bucket)
    blk0 = chunk_start // KV_BLOCK_SIZE
    blk_end = -(-(chunk_start + actual_len) // KV_BLOCK_SIZE)  # num_blocks_in_seq: only the real tokens' blocks
    chunk_pt = page_table_cols(num_blocks, blk0, blk_end, device)
    if IS_POLARIS:
        csi = int_input([1], ttnn.int32, device)
    else:
        import torch  # type: ignore[import-not-found]
        csi = int_input([1], ttnn.int32, device, torch.tensor([chunk_start], dtype=torch.int32))
    hidden = model.forward_prefill_chunk(tokens, cos, sin, csi, page_table, chunk_pt, valid_len=actual_len)
    return model.masked_bucket_logits(hidden, actual_len)


def run_qwen35_dualmode_prefill(wlname: str, device: Any, cfg: dict) -> None:
    assert isinstance(cfg, dict), 'cfg must be a dictionary'
    assert isinstance(wlname, str), 'wlname must be a string'
    n_layers, max_seq_len = common_config(cfg)
    seq_len = cfg.get('seq_len', 128)
    if not isinstance(seq_len, int) or not 1 <= seq_len <= max_seq_len:
        raise ValueError(f'seq_len must be an integer in [1, max_seq_len={max_seq_len}], got {seq_len!r}')

    args = Qwen35Args(n_layers=n_layers, max_seq_len=max_seq_len)
    logger.info(f'Building dual-mode Qwen3.5-9B prefill ({n_layers} layers, seq_len={seq_len}, '
                f'max_seq_len={max_seq_len})...')
    model = Qwen35Model(args, device)
    num_blocks = max_seq_len // KV_BLOCK_SIZE
    model.allocate_kv_caches(num_blocks)
    page_table = page_table_cols(num_blocks, 0, num_blocks, device)

    if seq_len < PREFILL_CHUNK:
        # text_demo.py:1488-1490: a short prompt is one masked fixed-bucket prefill.
        logits = _masked_bucket(model, device, seq_len, 0, num_blocks, page_table)
    else:
        # model.py:4296-4367 prefill_traced_chunked: one chunk forward per full chunk, then the remainder.
        num_full = seq_len // PREFILL_CHUNK
        tail = seq_len - num_full * PREFILL_CHUNK
        blocks_per_chunk = PREFILL_CHUNK // KV_BLOCK_SIZE
        hidden = None
        for c in range(num_full):
            cs = c * PREFILL_CHUNK
            tokens = int_input([1, PREFILL_CHUNK], ttnn.uint32, device)
            cos, sin = model.prefill_rot_mats(cs, PREFILL_CHUNK)
            if IS_POLARIS:
                csi = int_input([1], ttnn.int32, device)
            else:
                import torch  # type: ignore[import-not-found]
                csi = int_input([1], ttnn.int32, device, torch.tensor([cs], dtype=torch.int32))
            blk0 = cs // KV_BLOCK_SIZE
            chunk_pt = page_table_cols(num_blocks, blk0, blk0 + blocks_per_chunk, device)
            hidden = model.forward_prefill_chunk(tokens, cos, sin, csi, page_table, chunk_pt, valid_len=None)
        if tail > 0:
            logits = _masked_bucket(model, device, tail, num_full * PREFILL_CHUNK, num_blocks, page_table)
        else:
            logits = model.chunk_row_logits(hidden, (seq_len - 1) - (num_full - 1) * PREFILL_CHUNK)

    expected = [1, 1, args.vocab_size]
    if list(logits.shape) == expected:
        logger.info(f'Prefill logits shape is correct {expected}')
    else:
        logger.warning(f'Prefill logits shape {list(logits.shape)} != expected {expected}')
    logger.info('Finished dual-mode Qwen3.5-9B prefill.')


if __name__ == '__main__':
    dev = ttnn.open_device(device_id=0)
    run_qwen35_dualmode_prefill('qwen35_dualmode', dev, {'n_layers': 4, 'seq_len': 128, 'max_seq_len': 4096})
